# SPDX-License-Identifier: Apache-2.0
"""The CPU-only Volume checks stay off the 8xB200 container: no GPU, its own memory, called around train,
with behavioral tests running modal_app functions against a stubbed Modal SDK."""
import ast
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

SOURCE = RL_DIR / "modal_app.py"
TEXT = SOURCE.read_text(encoding="utf-8")
TREE = ast.parse(TEXT)


def function(name):
    return next(node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name == name)


def decorators(node):
    return [ast.unparse(decorator) for decorator in node.decorator_list]


def body_source(node):
    return ast.unparse(node)


def _load_modal_app_with_stub(monkeypatch):
    """Import ``modal_app.py`` under a lightweight in-memory ``modal`` stub so its real functions execute offline."""
    stub = types.ModuleType("modal")

    class _FakeImage:
        @classmethod
        def from_registry(cls, *a, **k):
            return cls()

        def entrypoint(self, *a, **k):
            return self

        def add_local_dir(self, *a, **k):
            return self

    class _FakeVolume:
        def __init__(self):
            self.events = []

        @classmethod
        def from_name(cls, *a, **k):
            return cls()

        def reload(self):
            self.events.append("reload")

        def commit(self):
            self.events.append("commit")

    class _FakeFunc:
        def __init__(self, fn):
            self._raw_f_ = fn
            self.raw_f = fn
            self.remote = fn

        def __call__(self, *a, **k):
            return self._raw_f_(*a, **k)

    class _FakeApp:
        def __init__(self, name):
            self.name = name

        def function(self, *a, **k):
            return lambda fn: _FakeFunc(fn)

        def local_entrypoint(self, *a, **k):
            return lambda fn: _FakeFunc(fn)

    stub.App = _FakeApp
    stub.Image = _FakeImage
    stub.Volume = _FakeVolume
    stub.is_local = lambda: True

    monkeypatch.setitem(sys.modules, "modal", stub)
    spec = importlib.util.spec_from_file_location("_modal_app_behavioral", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cpu_checks_function_requests_no_gpu_and_declares_its_memory():
    checks = function("cpu_checks")
    found = decorators(checks)
    assert any("app.function" in item for item in found)
    assert not any("gpu" in item for item in found)
    assert any("memory=CPU_CHECK_MEMORY" in item for item in found)
    assert "CPU_CHECK_MEMORY = 32768" in TEXT


def test_the_cpu_checks_run_the_export_digest_before_and_the_parameter_check_after_training():
    checks = body_source(function("cpu_checks"))
    assert "'export'" in checks and "check_export" in checks
    assert "'params'" in checks and "require_change" in checks
    assert "latest_checkpoint" in checks and "bind_checkpoint" in checks
    # B6: cheap JSON/arm_guard/save_plan checks run BEFORE hashing the ~60 GB export
    assert checks.index("check_arm_can_learn") < checks.index("check_export")
    assert checks.index("save_plan") < checks.index("check_export")
    # B2: require_change runs BEFORE bind_checkpoint and volume.commit()
    assert checks.index("require_change") < checks.index("bind_checkpoint") < checks.index("volume.commit()")


def test_training_no_longer_runs_the_cpu_checks_on_the_gpu_container():
    train = body_source(function("train"))
    assert "check_export" not in train
    assert "param_check" not in train


def test_the_local_entrypoint_calls_the_cpu_function_around_training():
    main = body_source(function("main"))
    assert "cpu_checks.remote('export'" in main
    assert "cpu_checks.remote('params'" in main
    assert main.index("cpu_checks.remote('export'") < main.index("train.remote(") < main.index("cpu_checks.remote('params'")


def test_the_volume_checks_import_the_repo_modules_inside_the_function():
    checks = body_source(function("cpu_checks"))
    assert "sys.path.insert(0, RL_DIR)" in checks
    assert "import param_check" in checks


def test_every_volume_reader_reloads_before_reading():
    """A warm Modal container keeps its startup snapshot: each function that reads the Volume reloads first, or a
    reused container misses the previous step's commit (a checkpoint, a generation pointer, generation.json)."""
    for name, read in (("rollouts", "Popen"), ("groups_generation", "resolve_generation"),
                       ("cpu_checks", "if action"), ("train", "resolve_generation")):
        body = body_source(function(name))
        assert "volume.reload()" in body, name
        assert body.index("volume.reload()") < body.index(read), name


def test_every_volume_writer_commits_after_its_writes():
    checks = body_source(function("cpu_checks"))
    assert checks.index("bind_checkpoint") < checks.index("volume.commit()")
    train = body_source(function("train"))
    assert train.index("write_generation") < train.index("volume.commit()")
    # and the run's outputs after torchrun are committed in a finally block
    assert train.count("volume.commit()") >= 2 and train.index("torchrun") < train.rindex("volume.commit()")


# ---------------------------------------------------------------- behavioral tests (Part A #13, B1, B2, B5, B6)


def test_rollouts_reloads_before_serving_and_commits_in_finally(monkeypatch):
    mod = _load_modal_app_with_stub(monkeypatch)
    events = []
    monkeypatch.setattr(mod.volume, "reload", lambda: events.append("reload"))
    monkeypatch.setattr(mod.volume, "commit", lambda: events.append("commit"))
    monkeypatch.setattr(mod, "_mkdirs", lambda *a: events.append("mkdirs"))
    server = SimpleNamespace(terminate=lambda: events.append("terminate"), wait=lambda **k: None)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: events.append("popen") or server)
    monkeypatch.setattr(mod, "_wait_for_server", lambda *a: None)
    monkeypatch.setattr(mod, "_run", lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "x")))

    with pytest.raises(subprocess.CalledProcessError):
        mod.rollouts._raw_f_(mod.CASES_FILE, "/out", 8, 4, 0, "rev", "a" * 64)
    assert events == ["reload", "mkdirs", "popen", "terminate", "commit"]


def test_train_commits_volume_in_finally_even_when_torchrun_crashes(tmp_path, monkeypatch):
    import build_groups
    import soft_reward

    mod = _load_modal_app_with_stub(monkeypatch)
    monkeypatch.setattr(mod, "RL_DIR", str(RL_DIR))
    monkeypatch.setattr(mod, "DATA_DIR", str(tmp_path / "rl"))

    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    report = {"verified": True, "reward": soft_reward.reward_spec(), "generation": "gen1", "export_digest": "d1"}
    (gen_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(build_groups, "resolve_generation", lambda root: (gen_dir, "gen1"))

    events = []
    monkeypatch.setattr(mod.volume, "reload", lambda: events.append("reload"))
    monkeypatch.setattr(mod.volume, "commit", lambda: events.append("commit"))
    monkeypatch.setattr(
        mod,
        "_run",
        lambda *a, **k: (events.append("torchrun"), (_ for _ in ()).throw(subprocess.CalledProcessError(1, "torchrun"))),
    )

    with pytest.raises(subprocess.CalledProcessError):
        mod.train._raw_f_("a", str(gen_dir), tag="t", pilot=True, generation="gen1")
    assert events == ["reload", "commit", "torchrun", "commit"]


def test_cpu_checks_export_runs_cheap_checks_and_save_plan_before_export_hash(tmp_path, monkeypatch):
    import build_groups
    import collect_rollouts
    import soft_reward

    mod = _load_modal_app_with_stub(monkeypatch)
    monkeypatch.setattr(mod, "RL_DIR", str(RL_DIR))

    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    monkeypatch.setattr(build_groups, "resolve_generation", lambda root: (gen_dir, "gen1"))

    hash_calls = []
    monkeypatch.setattr(collect_rollouts, "check_export", lambda digest, model_dir: hash_calls.append(digest))

    def write_report(**overrides):
        base = {
            "verified": True,
            "reward": soft_reward.reward_spec(),
            "generation": "gen1",
            "export_digest": "d1",
            "kept": 192,
            "group_size": 4,
            "unequal_reward_groups": {"arm_a": 192, "arm_b": 192},
            "lengths": {"cap": 92160, "completion_cap": 6144},
        }
        base.update(overrides)
        (gen_dir / "report.json").write_text(json.dumps(base), encoding="utf-8")

    # 1. Unverified report fails BEFORE hashing the ~60 GB export (B6)
    write_report(verified=False)
    with pytest.raises(SystemExit, match="verified"):
        mod.cpu_checks._raw_f_("export", str(gen_dir), arm="a")
    assert hash_calls == []

    # 2. 200 groups -> 13 steps -> save_steps 6, save_total_limit 2 rotates out checkpoint-6 -> fails BEFORE hash (B5 + B6)
    write_report(kept=200, unequal_reward_groups={"arm_a": 200, "arm_b": 200})
    with pytest.raises(SystemExit, match="rotate out"):
        mod.cpu_checks._raw_f_("export", str(gen_dir), arm="a")
    assert hash_calls == []

    # 3. 192 groups -> 12 steps -> saves [6, 12], nothing rotated -> passes and hashes export once!
    write_report(kept=192, unequal_reward_groups={"arm_a": 192, "arm_b": 192})
    res = mod.cpu_checks._raw_f_("export", str(gen_dir), arm="a")
    assert hash_calls == ["d1"]
    assert res["save_plan"]["a"] == {"saves": [6, 12], "kept": [6, 12], "rotated_out": []}

    # 4. Pilot with 16 cases and 1 unequal group passes arm_guard + save_plan (1 step, saved)
    hash_calls.clear()
    write_report(kept=16, unequal_reward_groups={"arm_a": 1, "arm_b": 1})
    res_mem = mod.cpu_checks._raw_f_("export", str(gen_dir), arm="both", pilot=True)
    assert hash_calls == ["d1"]
    assert res_mem["save_plan"]["a"]["kept"] == [1]

    # 5. All-zero 16-case selection STILL fails arm_guard before hashing (B1)
    hash_calls.clear()
    write_report(kept=16, unequal_reward_groups={"arm_a": 0, "arm_b": 1})
    with pytest.raises(SystemExit, match="no group is guaranteed"):
        mod.cpu_checks._raw_f_("export", str(gen_dir), arm="a", pilot=True)
    assert hash_calls == []


def test_cpu_checks_params_verifies_before_binding_and_supports_memtest(tmp_path, monkeypatch):
    import param_check
    import train_attempt

    mod = _load_modal_app_with_stub(monkeypatch)
    monkeypatch.setattr(mod, "RL_DIR", str(RL_DIR))

    attempt = tmp_path / "attempt-1"
    out = attempt / "out"
    ckpt = out / "checkpoint-1"
    ckpt.mkdir(parents=True)
    train_attempt.write_generation(attempt, generation="gen1", groups="/g", export_digest="d1")

    events = []
    monkeypatch.setattr(mod.volume, "reload", lambda: events.append("reload"))
    monkeypatch.setattr(mod.volume, "commit", lambda: events.append("commit"))
    monkeypatch.setattr(param_check, "latest_checkpoint", lambda target: ckpt)

    # 1. If require_change fails, bind_checkpoint and volume.commit() must NOT run (B2)
    monkeypatch.setattr(param_check, "require_change", lambda *a, **k: (_ for _ in ()).throw(SystemExit("did not change")))
    with pytest.raises(SystemExit, match="did not change"):
        mod.cpu_checks._raw_f_("params", str(out), label="arm a")
    assert events == ["reload"]
    assert "checkpoint" not in json.loads((attempt / "generation.json").read_text(encoding="utf-8"))

    # 2. Under memtest=True, require_change is NOT called, require_finite IS called, then bind + commit (B1 + B2)
    events.clear()
    monkeypatch.setattr(param_check, "require_change", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must skip")))
    monkeypatch.setattr(
        param_check,
        "require_finite",
        lambda *a, **k: events.append("require_finite") or {"checked": 1, "changed": 0, "unchanged": 1},
    )
    res = mod.cpu_checks._raw_f_("params", str(out), label="arm a", memtest=True)
    assert events == ["reload", "require_finite", "commit"]
    assert res["changed"] == 0
    assert json.loads((attempt / "generation.json").read_text(encoding="utf-8"))["checkpoint"] == "out/checkpoint-1"

    # 3. Under memtest=True with nonfinite checkpoint, fails and does NOT bind/commit
    events.clear()
    attempt2 = tmp_path / "attempt-2"
    out2 = attempt2 / "out"
    (out2 / "checkpoint-1").mkdir(parents=True)
    train_attempt.write_generation(attempt2, generation="gen1", groups="/g", export_digest="d1")
    monkeypatch.setattr(param_check, "latest_checkpoint", lambda target: out2 / "checkpoint-1")
    monkeypatch.setattr(param_check, "require_finite", lambda *a, **k: (_ for _ in ()).throw(SystemExit("not finite")))
    with pytest.raises(SystemExit, match="not finite"):
        mod.cpu_checks._raw_f_("params", str(out2), label="arm a", memtest=True)
    assert events == ["reload"]
    assert "checkpoint" not in json.loads((attempt2 / "generation.json").read_text(encoding="utf-8"))

    # 4. Under memtest=True with NO checkpoint, still fails
    monkeypatch.setattr(param_check, "latest_checkpoint", lambda target: None)
    with pytest.raises(SystemExit, match="no safetensors checkpoint"):
        mod.cpu_checks._raw_f_("params", str(out2), label="arm a", memtest=True)


def test_main_enforces_memtest_requires_pilot_and_forwards_flag(monkeypatch):
    mod = _load_modal_app_with_stub(monkeypatch)
    with pytest.raises(SystemExit, match="--memtest requires --pilot"):
        mod.main._raw_f_(step="train", arm="a", pilot=False, memtest=True)

    calls = []
    monkeypatch.setattr(mod.groups_generation, "remote", lambda *a, **k: "gen-dir")
    monkeypatch.setattr(mod.cpu_checks, "remote", lambda *a, **k: calls.append((a, k)) or {"ok": True})
    monkeypatch.setattr(mod.train, "remote", lambda *a, **k: "/attempt/out")
    mod.main._raw_f_(step="train", arm="a", pilot=True, memtest=True, tag="memtest")
    assert calls[0][0][0] == "export" and calls[0][1]["pilot"] is True
    assert calls[1][0][0] == "params" and calls[1][1]["memtest"] is True


def test_audited_dispatch_preserves_generation_and_new_model(tmp_path, monkeypatch):
    import audited_rl  # noqa: PLC0415
    import build_groups  # noqa: PLC0415
    import collect_rollouts  # noqa: PLC0415
    mod = _load_modal_app_with_stub(monkeypatch)
    monkeypatch.setattr(mod,"RL_DIR",str(RL_DIR))
    monkeypatch.setattr(mod,"DATA_DIR",str(tmp_path))
    monkeypatch.setattr(build_groups,"resolve_generation",lambda root:(tmp_path,"gen"))
    report={"generation":"gen","verified":True,"reward":audited_rl.reward_spec(),
            "export_digest":"d1","kept":48,"group_size":4,"train_sha256":audited_rl.TRAIN_SHA256,
            "pool_sha256":audited_rl.POOL_SHA256,
            "unequal_reward_groups":{"arm_a":35,"arm_b":34},"lengths":{"cap":92160,"completion_cap":6144}}
    (tmp_path/"report.json").write_text(json.dumps(report))
    (tmp_path/"checks").mkdir()
    path=tmp_path/"checks/gen.json"
    checks={"generation":"gen","sampler_sha256":"a"*64,"updates_per_arm":3,"review_passed":None,
            "changed_groups":{"BR":5},"config_sha256":mod.audited_config_digest(48)}
    path.write_text(json.dumps(checks))
    calls=[]
    monkeypatch.setattr(collect_rollouts,"check_export",lambda sha,model_dir:calls.append((sha,model_dir)))
    with pytest.raises(SystemExit):
        mod.cpu_checks("export","some",audited=True, generation="gen")
    assert not calls
    result=mod.cpu_checks("export","some",audited=True,pilot=True,generation="gen")
    assert set(result["outlook"])=={"a","b"}
    assert calls==[("d1",mod.AUDITED_MODEL_DIR)]
    assert mod.AUDITED_MODEL_DIR!=mod.MODEL_DIR
    path.write_text(json.dumps({**checks,"generation":"other"}))
    with pytest.raises(SystemExit):
        mod.cpu_checks("export","some",audited=True,pilot=True,generation="gen")
