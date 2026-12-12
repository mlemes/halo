# SPDX-License-Identifier: Apache-2.0
"""The CPU-only Volume checks stay off the 8xB200 container: no GPU, its own memory, called around train."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = Path(__file__).resolve().parents[1] / "modal_app.py"
TEXT = SOURCE.read_text(encoding="utf-8")
TREE = ast.parse(TEXT)


def function(name):
    return next(node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name == name)


def decorators(node):
    return [ast.unparse(decorator) for decorator in node.decorator_list]


def body_source(node):
    return ast.unparse(node)


def test_the_cpu_checks_function_requests_no_gpu_and_declares_its_memory():
    checks = function("cpu_checks")
    found = decorators(checks)
    assert any("app.function" in item for item in found)
    assert not any("gpu" in item for item in found)
    assert any("memory=CPU_CHECK_MEMORY" in item for item in found)
    assert "CPU_CHECK_MEMORY = 16384" in TEXT


def test_the_cpu_checks_run_the_export_digest_before_and_the_parameter_check_after_training():
    checks = body_source(function("cpu_checks"))
    assert "'export'" in checks and "check_export" in checks
    assert "'params'" in checks and "require_change" in checks
    assert "latest_checkpoint" in checks and "bind_checkpoint" in checks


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
