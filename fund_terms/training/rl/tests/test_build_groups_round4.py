# SPDX-License-Identifier: Apache-2.0
"""Review round 4 (#9, #10, #11, M2): a rollout-content digest in the manifest, content-verified generation reads, a
re-merge that compares staged hashes, the expected train digest from the release's SHA256SUMS, and a production train
that requires a verified report."""
import json

import pytest

import build_groups as bg
import collect_rollouts as cr
from conftest import write_jsonl
from test_build_groups_review import one_case, priced
from test_build_groups_round3 import _argv, _export, _inputs, _manifest, _record


def _production(tmp_path, **manifest):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export, **manifest)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    return rp, argv, out


# ------------------------------------------------------------------ #9 rollout-content digest


def test_production_merge_refuses_rollouts_edited_after_collection(tmp_path, capsys):
    rp, argv, out = _production(tmp_path)
    rows = [json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines()]
    rows[0]["completions"][0] += " edited"
    write_jsonl(rp, rows)
    assert bg.main(argv) == 2 and "rollouts" in capsys.readouterr().err and not out.exists()


def test_production_merge_requires_the_digest_in_the_manifest(tmp_path, capsys):
    rp, argv, out = _production(tmp_path, rollouts_sha256=None)
    assert bg.main(argv) == 2 and "rollouts_sha256" in capsys.readouterr().err and not out.exists()


def test_production_merge_with_an_untouched_rollouts_file_passes(tmp_path):
    _, argv, out = _production(tmp_path)
    assert bg.main(argv) == 0


def test_a_manifest_digest_that_exists_is_checked_even_when_unverified_is_allowed(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    _manifest(rp, cp, _export(tmp_path), rollouts_sha256="0" * 64)
    argv = _argv(rp, cp, wp, tmp_path / "g", "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")
    assert bg.main(argv) == 2 and "rollouts" in capsys.readouterr().err


def test_collector_writes_the_digest_and_refreshes_it_on_resume(tmp_path, mock_server, cases_path):
    out = tmp_path / "r.jsonl"
    args = ["--cases", str(cases_path), "--out", str(out), "--base-url", mock_server.base_url, "--model", "m",
            "--seed", "0", "--group-size", "4", "--revision", "rev"]
    assert cr.main([*args, "--n-cases", "2"]) == 0
    manifest = json.loads(out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8"))
    assert manifest["rollouts_sha256"] == cr.rollouts_digest(out)
    first = manifest["rollouts_sha256"]
    # the digest depends on the content, not the file order
    rows = out.read_text(encoding="utf-8").splitlines()
    out2 = tmp_path / "r2.jsonl"
    out2.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
    assert cr.rollouts_digest(out2) == first
    rows = [json.loads(line) for line in rows]
    rows[0]["completions"][0] += "x"
    write_jsonl(out2, rows)
    assert cr.rollouts_digest(out2) != first


# ------------------------------------------------------------------ #11 content-derived generation id


def _published(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")
    assert bg.main(argv) == 0
    return argv, out, bg.resolve_generation(out)[0]


def test_direct_generation_read_recomputes_the_id(tmp_path):
    _, _, directory = _published(tmp_path)
    assert bg.resolve_generation(directory)[1] == directory.name
    (directory / "arm_a.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="content"):
        bg.resolve_generation(directory)


def test_direct_read_of_a_renamed_or_edited_report_is_refused(tmp_path):
    _, _, directory = _published(tmp_path)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    report["kept"] += 1
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="content"):
        bg.resolve_generation(directory)
    renamed = directory.with_name("0" * 20)
    directory.rename(renamed)
    with pytest.raises(ValueError):
        bg.resolve_generation(renamed)


def test_remerge_refuses_an_existing_generation_whose_files_differ_from_the_staged_ones(tmp_path, capsys):
    argv, out, directory = _published(tmp_path)
    (directory / "arm_b.jsonl").write_text("{}\n", encoding="utf-8")  # an edited file under the same id
    assert bg.main(argv) == 2 and "differs" in capsys.readouterr().err
    assert (directory / "arm_b.jsonl").read_text(encoding="utf-8") == "{}\n"  # not blessed, not repaired silently
    with pytest.raises(ValueError):
        bg.resolve_generation(out)


def test_remerge_of_identical_content_reuses_the_generation(tmp_path):
    argv, out, directory = _published(tmp_path)
    assert bg.main(argv) == 0 and bg.resolve_generation(out)[0] == directory


# ------------------------------------------------------------------ M2 release SHA256SUMS


def test_release_sums_digest_is_the_train_entry_not_the_file_being_uploaded(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    out = tmp_path / "groups"
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{bg.file_sha256(cp)}  validation.jsonl\n{'1' * 64}  train.jsonl\n", encoding="utf-8")
    assert bg.main(_argv(rp, cp, wp, out, "--release-sums", str(sums), "--export-dir", str(export))) == 2
    assert "SHA256SUMS" in capsys.readouterr().err and not out.exists()
    sums.write_text("no train entry here\n", encoding="utf-8")
    assert bg.main(_argv(rp, cp, wp, out, "--release-sums", str(sums), "--export-dir", str(export))) == 2
    assert "SHA256SUMS" in capsys.readouterr().err


def test_release_sums_accepts_a_star_prefixed_name(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{bg.file_sha256(cp)} *train.jsonl\n", encoding="utf-8")
    assert bg.main(_argv(rp, cp, wp, tmp_path / "g", "--release-sums", str(sums), "--export-dir", str(export))) == 0


# ------------------------------------------------------------------ #10 / #6 train attempt (helpers in train_attempt.py)


def test_production_train_requires_a_verified_report():
    import train_attempt as ta

    ta.require_verified({"verified": True})
    for report in ({"verified": False}, {}, {"verified": "yes"}, {"verified": 1}):
        with pytest.raises(SystemExit, match="verified"):
            ta.require_verified(report)


def test_each_attempt_gets_a_fresh_dir_and_generation_json_is_bound_to_its_checkpoint(tmp_path):
    import train_attempt as ta

    first = ta.new_attempt_dir(tmp_path / "runs" / "grpo-arm-a")
    second = ta.new_attempt_dir(tmp_path / "runs" / "grpo-arm-a")
    assert first != second and first.is_dir() and second.is_dir() and first.parent == second.parent
    assert not (first / "generation.json").exists()  # nothing is written before the guard passes
    ta.write_generation(first, generation="g1", groups="/g", export_digest="d")
    (first / "checkpoint-3").mkdir()
    ta.bind_checkpoint(first, first / "checkpoint-3")
    record = json.loads((first / "generation.json").read_text(encoding="utf-8"))
    assert record["generation"] == "g1" and record["checkpoint"] == "checkpoint-3" and record["attempt"] == first.name
    with pytest.raises(SystemExit, match="outside"):
        ta.bind_checkpoint(first, second / "checkpoint-3")  # another attempt's checkpoint cannot be bound


def test_train_writes_generation_json_after_the_guard_into_a_fresh_attempt_dir():
    import inspect

    modal_app = pytest.importorskip("modal_app")
    body = inspect.getsource(modal_app.train._raw_f_)
    assert "require_verified(report)" in body
    assert body.index("new_attempt_dir") < body.index("write_generation") < body.index("torchrun")
    # the arm guard and the caps are checked by the CPU-only export check, before the GPU container starts
    checks = inspect.getsource(modal_app.cpu_checks._raw_f_)
    assert "check_arm_can_learn" in checks and "check_arm_can_learn" not in body
    assert "latest_checkpoint" in checks and "check_export" in checks
    # the checkpoint is verified BEFORE it is bound, by the CPU-only check after training, never inside the GPU container
    assert checks.index("latest_checkpoint") < checks.index("require_change") < checks.index("bind_checkpoint")
    assert "bind_checkpoint" not in body
    assert '"generation.json"' not in body.replace("train_attempt", "")  # written only through the helper
