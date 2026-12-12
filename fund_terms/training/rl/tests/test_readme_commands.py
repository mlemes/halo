# SPDX-License-Identifier: Apache-2.0
"""Astra round 6 (#4): every flag in a command of the RL and local-smoke READMEs, and in the launcher script, exists in
the current argparse parser or Modal entrypoint it calls."""
import ast
import re
import subprocess
from pathlib import Path

import pytest

RL = Path(__file__).resolve().parents[1]
SMOKE = RL.parent / "local_smoke"
HALO = RL.parents[2]
SCRIPTS = {"collect_rollouts.py": RL / "collect_rollouts.py", "build_groups.py": RL / "build_groups.py",
           "param_check.py": RL / "param_check.py",
           "select_groups.py": RL / "select_groups.py",
           "preflight_gate.py": RL / "preflight_gate.py",
           "score_offline_grpo.py": HALO / "scripts" / "before_training" / "score_offline_grpo.py"}
FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


def _commands(path: Path):
    """Each command in the fenced shell blocks, with backslash continuations joined."""
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```(?:bash|sh)\n(.*?)```", text, flags=re.S)
    for block in blocks:
        subprocess.run(["bash", "-n"], input=block, text=True, check=True, capture_output=True)
        for command in re.sub(r"\\\n\s*", " ", block).splitlines():
            yield command.split("#", 1)[0]


def _entrypoint_flags():
    """Read the local entrypoint's parameters without importing the Modal SDK."""
    module = ast.parse((RL / "modal_app.py").read_text(encoding="utf-8"))
    main = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    return {"--" + arg.arg.replace("_", "-") for arg in (*main.args.args, *main.args.kwonlyargs)}


def _declared(script: Path) -> set[str]:
    return set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', script.read_text(encoding="utf-8")))


def _check(command: str, where: str, errors: list):
    flags = set(FLAG.findall(command))
    if "modal_app.py" in command and "modal run" in command:
        known = _entrypoint_flags()
    else:
        script = next((name for name in SCRIPTS if name in command), None)
        if script is None:
            return
        known = _declared(SCRIPTS[script])
    for flag in sorted(flags - known):
        errors.append(f"{where}: {flag} is not a flag of {command.strip()[:80]}")


@pytest.mark.parametrize("readme", [RL / "README.md", SMOKE / "README.md"], ids=["rl", "local_smoke"])
def test_readme_commands_use_current_flags(readme):
    errors = []
    for command in _commands(readme):
        _check(command, readme.name, errors)
    assert not errors, errors


def test_the_launcher_script_calls_use_current_flags():
    errors = []
    script = SMOKE / "run_local_smoke.sh"
    text = re.sub(r"\\\n\s*", " ", script.read_text(encoding="utf-8"))
    for line in text.splitlines():
        _check(line.split("#", 1)[0], script.name, errors)
    assert not errors, errors


def test_the_readme_documents_the_rollouts_tag():
    text = (RL / "README.md").read_text(encoding="utf-8")
    assert "--rollouts-tag" in text
    assert "--rollouts-tag" in _entrypoint_flags()


def test_launcher_script_parses():
    assert subprocess.run(["bash", "-n", str(SMOKE / "run_local_smoke.sh")]).returncode == 0


def test_launcher_refuses_a_used_work_dir_before_changing_it(tmp_path):
    import subprocess
    work = tmp_path / "work"; work.mkdir(); (work / "asserted.json").write_text("old\n")
    script = Path(__file__).resolve().parents[2] / "local_smoke" / "run_local_smoke.sh"
    env = {"PATH": "/usr/bin:/bin", "HALO_VENV": "x", "VLLM_VENV": "x", "DATASET": "x", "WORK": str(work)}
    p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and "not empty" in p.stderr
    assert (work / "asserted.json").read_text() == "old\n" and sorted(x.name for x in work.iterdir()) == ["asserted.json"]
