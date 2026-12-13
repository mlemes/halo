"""Offline contract tests for retrain.py; they only run --dry-run and never train."""

import ast
import pathlib
import subprocess
import sys

SFT_DIR = pathlib.Path(__file__).resolve().parents[1]
RETRAIN = SFT_DIR / "retrain.py"
MODAL_APP = SFT_DIR / "modal_app.py"


def _dry(tmp_path, *flags):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, "-B", str(RETRAIN), "--out", str(out), "--dry-run", *flags],
        capture_output=True,
        text=True,
        cwd=SFT_DIR,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"},
    )
    return proc, out


def _modal_const(name):
    tree = ast.parse(MODAL_APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def test_no_modal_import_or_pip():
    tree = ast.parse(RETRAIN.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        )
        assert not any(n.split(".")[0] == "modal" or n == "modal_app" for n in names)
    assert "pip install" not in RETRAIN.read_text(encoding="utf-8")


def test_dry_run_v2_default_plan_and_writes_nothing(tmp_path):
    proc, out = _dry(tmp_path)
    text = proc.stdout
    assert proc.returncode == 0, proc.stderr
    assert not out.exists() and list(tmp_path.iterdir()) == []
    assert "prepare_data.py" in text and "--source hf" in text and "--eval-cases 300" in text
    assert "--max-length 98304" in text and "42" in text
    assert "torchrun --nproc_per_node=8 scripts/training/sft.py" in text
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in text
    assert "report_to" in text and "none" in text and "trackio" not in text.lower()
    assert _modal_const("MODEL_REVISION") in text
    for step in ("32", "25"):
        assert step in text
    assert "--source audited" not in text


def test_dry_run_audited_plan(tmp_path):
    proc, out = _dry(tmp_path, "--audited")
    text = proc.stdout
    assert proc.returncode == 0, proc.stderr
    assert not out.exists()
    assert "--source audited" in text and "--eval-cases 0" in text
    assert "--eval-cases 300" not in text
    assert "--max-length 98304" in text
    assert "warmup_steps" in text and "eval_steps" in text and "save_steps" in text


def test_refuses_existing_out_without_overwriting(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "keep").write_text("x")
    proc = subprocess.run(
        [sys.executable, "-B", str(RETRAIN), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=SFT_DIR,
        timeout=60,
    )
    assert proc.returncode != 0
    assert (out / "keep").read_text() == "x"
