"""Black-box tests for the opt-in audited SFT source (``--source audited`` / ``--audited``).

Hub and Modal are stubbed; nothing needs the network, a GPU or a Modal account.
Run: python -m pytest -q fund_terms/training/sft/tests/test_audited_sft.py
"""
import importlib
import json
import pathlib
import shutil
import sys
import types

import pytest

SFT_DIR = pathlib.Path(__file__).resolve().parents[1]
for path in (SFT_DIR, SFT_DIR / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import audited  # noqa: E402
import prepare_data  # noqa: E402
from test_modal_app_helpers import _fake_train_env, _info, load_modal_app, write_run  # noqa: E402
from test_prepare_data_helpers import FakeTokenizer, case, write_split, write_sums  # noqa: E402

REPO = "gambitech/fund-terms-review-sft-audited-3486-public"
REVISION = "d24873421f6d22138022c5457c70f8746075cdf3"
ALLOWED = {"train.jsonl", "validation.jsonl", "SHA256SUMS"}
FIXED = 98304


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Stub huggingface_hub; record every download call and serve a small fake release."""
    calls = []
    release = tmp_path / "hub"
    write_split(release, "train", [case("a", 3), case("a", 3), case("b", 4)])
    write_split(release, "validation", [case("v", 2)])
    write_sums(release, ["train.jsonl", "validation.jsonl"])

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(release)

    stub = types.ModuleType("huggingface_hub")
    stub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    return calls


def run_prepare(tmp_path, *extra, max_length=FIXED):
    argv = ["--source", "audited", "--out", str(tmp_path / "out"), "--max-length", str(max_length), *extra]
    tokenizer = FakeTokenizer()
    tokenizer.name_or_path = prepare_data.MODEL
    return prepare_data.main(argv, tokenizer=tokenizer)


def test_audited_download_pin_and_allowlist(hub, tmp_path):
    assert prepare_data.resolve_source("audited") == tmp_path / "hub"
    (request,) = hub
    assert request["repo_id"] == REPO
    assert request["revision"] == REVISION
    assert request["repo_type"] == "dataset"
    assert set(request["allow_patterns"]) == ALLOWED


def test_audited_refuses_wrong_content_with_valid_local_checksums(hub, tmp_path):
    with pytest.raises(ValueError, match="pinned audited SHA-256"):
        run_prepare(tmp_path)
    assert hub
    assert not (tmp_path / "out" / "hf_dataset").exists()


@pytest.mark.parametrize("max_length", [16384, 131072, 98305])
def test_audited_requires_the_fixed_98304_length(hub, tmp_path, max_length):
    with pytest.raises((ValueError, SystemExit)):
        run_prepare(tmp_path, max_length=max_length)
    assert not hub, "a refused length must fail before any download"


@pytest.mark.parametrize("extra", [["--limit", "10"], ["--eval-cases", "50"], ["--hf-revision", "main"]])
def test_audited_refuses_subsetting_and_revision_override(hub, tmp_path, extra):
    with pytest.raises((ValueError, SystemExit)):
        run_prepare(tmp_path, *extra)
    assert not hub


def test_hf_source_still_uses_legacy_pin(hub, tmp_path):
    assert prepare_data.resolve_source("hf") == tmp_path / "hub" / "fund-terms-review/sft-2026-12-06"
    assert hub[0]["repo_id"] == "gambitech/whitecircle-halo-finance-2026"


def test_local_source_unchanged_and_keeps_repeats(hub, tmp_path):
    source = tmp_path / "src"
    write_split(source, "train", [case("a", 3), case("a", 3), case("b", 4)])
    write_split(source, "validation", [case("v", 2)])
    code = prepare_data.main(["--source", str(source), "--out", str(tmp_path / "o"), "--max-length", "16384",
                              "--no-save-to-disk"], tokenizer=FakeTokenizer())
    assert code == 0
    kept = [json.loads(line)["id"] for line in (tmp_path / "o" / "train.jsonl").read_text().splitlines()]
    assert kept == ["a", "a", "b"]
    assert not hub


def test_unknown_source_selector_is_a_missing_directory(hub, tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data.main(["--source", "audited-typo", "--out", str(tmp_path / "o"), "--max-length", "16384"],
                          tokenizer=FakeTokenizer())


# ---- Modal selection ----

class Recorder:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def remote(self, *args, **kwargs):
        self.calls.append((self.name, args, kwargs))
        return {"ok": True}


@pytest.fixture
def modal_calls(monkeypatch):
    module = load_modal_app()
    calls = []
    for name in ("size_dataset", "memory_test", "train"):
        monkeypatch.setattr(module, name, Recorder(name, calls))
    return module, calls


@pytest.mark.parametrize("stage,expected,extra", [
    ("size", "size_dataset", {}),
    ("memtest", "memory_test", {"max_length": FIXED}),
    ("train", "train", {"max_length": FIXED, "run_name": "audited-run"}),
])
def test_audited_flag_reaches_every_stage(modal_calls, stage, expected, extra):
    module, calls = modal_calls
    module.main(stage=stage, audited=True, **extra)
    (name, args, kwargs), = calls
    assert name == expected
    assert kwargs.get("audited") is True
    if stage == "memtest":
        assert kwargs["steps"] == 3


@pytest.mark.parametrize("stage,extra", [
    ("size", {}), ("memtest", {"max_length": 16384}), ("train", {"max_length": 16384, "run_name": "legacy"}),
])
def test_default_stays_legacy(modal_calls, stage, extra):
    module, calls = modal_calls
    module.main(stage=stage, **extra)
    (_, _, kwargs), = calls
    assert not kwargs.get("audited")


@pytest.mark.parametrize("stage,extra", [
    ("size", {"max_length": 16384}),
    ("size", {"limit": 5}),
    ("size", {"eval_cases": 10}),
    ("memtest", {"max_length": 16384}),
    ("train", {"max_length": 131072, "run_name": "r"}),
])
def test_audited_modal_rejects_invalid_options(modal_calls, stage, extra):
    module, calls = modal_calls
    with pytest.raises((ValueError, SystemExit)):
        module.main(stage=stage, audited=True, **extra)
    assert not calls


def test_short_schedule_and_checkpoint_selection(tmp_path, monkeypatch):
    def train(config):
        assert config["warmup_steps"] == 3
        assert config["report_to"] == "none"
        assert config["save_steps"] == config["eval_steps"] == 8
        saved = write_run(tmp_path / "checkpoint-fixture", [(8, 0.6), (16, 0.4)], [8, 16])
        shutil.copytree(saved, config["output_dir"])

    app = _fake_train_env(monkeypatch, tmp_path, train)
    monkeypatch.setattr(app, "_config_path", lambda: app.CONFIG)
    info = {**_info(), "source_revision": REVISION, "dataset_repo": REPO, "dataset_revision": REVISION}
    result = app._train_locked(FIXED, "new", "", info, "/data/sft_audited/hf_dataset", tmp_path / "new", "a1")
    assert result["best_checkpoint"]["best_step"] == 16
    assert result["dataset_revision"] == REVISION

    with pytest.raises(ValueError, match="dataset_repo"):
        app._train_locked(FIXED, "new", "a1/checkpoint-16", _info(), "/prepared", tmp_path / "new", "a2")


def test_full_release_roundtrip_and_reject_stale_tree(tmp_path, monkeypatch, request):
    pytest.importorskip("datasets")
    request.getfixturevalue("hub")
    app = load_modal_app()
    source = tmp_path / "hub"
    digests = {split: prepare_data._sha256(source / f"{split}.jsonl") for split in ("train", "validation")}
    monkeypatch.setattr(audited, "SPLIT_SHA256", digests)
    monkeypatch.setattr(audited, "SPLIT_COUNTS", {"train": 3, "validation": 1})
    monkeypatch.setattr(audited, "PREPARED_DIR", tmp_path / "out")
    assert run_prepare(tmp_path) == 0
    info = app.prepared_dataset_info(FIXED, exact=True, audited=True)
    assert info["dataset_revision"] == REVISION
    assert info["split_sha256"] == digests
    with pytest.raises(ValueError, match="revision"):
        app.prepared_dataset_info(FIXED, prepared_dir=tmp_path / "out")
    tree = pathlib.Path(info["hf_dataset"])
    next(tree.rglob("*.arrow")).write_bytes(b"stale")
    with pytest.raises(ValueError, match="Arrow"):
        app.prepared_dataset_info(FIXED, audited=True)


@pytest.mark.parametrize("audited_run", [True, False])
def test_refuse_partial_audited_epoch_and_unverified_legacy_resume(tmp_path, monkeypatch, audited_run):
    def unexpected(config):
        pytest.fail("unsafe configuration reached the trainer")

    app = _fake_train_env(monkeypatch, tmp_path, unexpected)
    info = _info()
    if audited_run:
        info.update(source_revision=REVISION, dataset_revision=REVISION, dataset_repo=REPO)
        change = "num_train_epochs: 0.5"
    else:
        change = "resume_from_checkpoint: /checkpoints/other/checkpoint-8"
    app._config_path().write_text(f"model_name_or_path: {app.MODEL}\n{change}\n")
    with pytest.raises(ValueError, match="epoch|resume"):
        app._train_locked(FIXED, "new", "", info, "/prepared", tmp_path / "new", "a1")


def test_package_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(SFT_DIR.parents[2]))
    load_modal_app()
    monkeypatch.delitem(sys.modules, "audited")
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path != str(SFT_DIR)])
    app = importlib.import_module("fund_terms.training.sft.modal_app")
    prep = importlib.import_module("fund_terms.training.sft.prepare_data")
    assert prep.is_hub_source("audited")
    assert app.MODEL == prep.MODEL


def test_staged_training_omits_hub_credentials(monkeypatch):
    monkeypatch.setenv("FT_SFT_STAGED", "1")
    app = load_modal_app()
    monkeypatch.setattr(app.modal.Secret, "from_dict", lambda env: env, raising=False)
    assert app._secrets() == [{"FT_SFT_STAGED": "1"}]
