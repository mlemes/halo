"""Static contract tests for the Modal SFT app; no Modal account or GPU is needed."""
import ast
import pathlib
import re
import sys

SFT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SFT_DIR))
MODAL_APP = SFT_DIR / "modal_app.py"
# A Hub token's shape: `hf_` and a long opaque body. Eight alphanumerics after the prefix is many an identifier
# (`hf_revision`, `hf_dataset`), so the guard matches only a token's length and stops at a word boundary.
HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")


def _derive_config():
    tree = ast.parse(MODAL_APP.read_text(encoding="utf-8"))
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "derive_config"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(MODAL_APP), "exec"), namespace)
    return namespace["derive_config"]


def test_source_parses_and_holds_the_pinned_contract():
    source = MODAL_APP.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODAL_APP))

    functions = {
        node.name for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"size_dataset", "memory_test", "train", "main", "derive_config"} <= functions

    for needle in (
        "B200:8",
        "blackwell-1.3.0",
        "4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b",
        "ft-sft-checkpoints",
        "ft-sft-data",
        "ft-hf-cache",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    ):
        assert needle in source

    assert not HF_TOKEN.search(source)
    assert "WANDB_API_KEY=" not in source
    assert 'Secret.from_name("wandb")' not in source
    gpu_image = source.split("gpu_image = (", 1)[1].split("\n)\n", 1)[0]
    assert ".pip_install(" not in gpu_image
    assert 'HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:' in source
    assert "app.deploy(" not in source
    assert "app.run(" not in source


def test_the_stages_use_the_prepared_dataset_dict():
    source = MODAL_APP.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODAL_APP))
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert 'PREPARED_DIR = Path("/data/sft_prepared")' in source
    # The prepared DatasetDict is read from the volume inside `prepared_dataset_info`, which verifies it against the
    # length report; there is no module-level path constant any more.
    info = functions["prepared_dataset_info"]
    info_source = ast.get_source_segment(source, info)
    assert 'hf_dataset = prepared_dir / "hf_dataset"' in info_source
    assert "report_file = prepared_dir / \"length_report.json\"" in info_source
    prepared_messages = [
        node.value for node in ast.walk(info)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert any("--stage size" in message for message in prepared_messages)

    size = functions["size_dataset"]
    assert size.args.defaults[0].value == 131072
    assert "rewrites" in ast.get_docstring(size, clean=False)

    for stage, exact in (("memory_test", False), ("train", True)):
        calls = [
            node for node in ast.walk(functions[stage])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "prepared_dataset_info"
        ]
        assert calls, f"{stage} does not verify the prepared split"
        # Only the full run needs the prepared ceiling to be exactly its own max_length.
        assert any(keyword.arg == "exact" for keyword in calls[0].keywords) == exact


def test_derive_config_is_pure_and_merges_overrides(tmp_path):
    derive_config = _derive_config()
    base = {
        "max_length": 16384,
        "output_dir": "checkpoints/original",
        "nested": {"keep": 1, "replace": 2},
        "dataset": ["original/data.jsonl"],
    }
    overrides = {
        "max_length": 32768,
        "output_dir": "/checkpoints/memtest/run",
        "nested": {"replace": 3},
        "report_to": "none",
    }

    merged = derive_config(base, overrides)

    assert merged["max_length"] == 32768
    assert merged["output_dir"] == "/checkpoints/memtest/run"
    assert merged["report_to"] == "none"
    assert merged["nested"] == {"replace": 3}
    assert base["max_length"] == 16384
    assert base["nested"] == {"keep": 1, "replace": 2}
    assert base["dataset"] == ["original/data.jsonl"]

    config_path = tmp_path / "config.yaml"
    config_path.write_text("max_length: 16384\noutput_dir: from-yaml\n", encoding="utf-8")
    from_path = derive_config(str(config_path), {"max_length": 8192})
    assert from_path == {"max_length": 8192, "output_dir": "from-yaml"}


def test_module_imports_with_required_objects():
    import pytest

    pytest.importorskip("modal")
    import modal_app

    assert modal_app.app.name == "ft-nemotron-sft"
    for name in ("size_dataset", "memory_test", "train", "main", "derive_config"):
        assert hasattr(modal_app, name)
    assert modal_app.derive_config({"a": 1}, {"a": 2}) == {"a": 2}
