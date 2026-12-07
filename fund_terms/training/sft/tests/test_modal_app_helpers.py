"""Unit tests for ``modal_app.py``'s pure helpers.

Modal is replaced by a stub, so nothing here needs a Modal account, a GPU or the network: the helpers are the
arithmetic and the file checks the jobs do, and the jobs themselves only add torchrun and the volumes.
"""
import hashlib
import importlib
import json
import pathlib
import sys
import types

import pytest

SFT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))


class _StubImage:
    """Enough of ``modal.Image`` for the module body: the chains must return something chainable."""

    def __init__(self):
        self.pip_packages = []

    @classmethod
    def debian_slim(cls, *args, **kwargs):
        return cls()

    @classmethod
    def from_registry(cls, *args, **kwargs):
        return cls()

    def pip_install(self, *packages):
        self.pip_packages.extend(packages)
        return self

    def add_local_file(self, *args, **kwargs):
        return self

    def add_local_dir(self, *args, **kwargs):
        return self


def _stub_modal():
    stub = types.ModuleType("modal")

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, *args, **kwargs):
            return lambda function: function

        def local_entrypoint(self, *args, **kwargs):
            return lambda function: function

    class _Named:
        name = "stub"

        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

    stub.App = App
    stub.Image = _StubImage
    stub.Volume = _Named
    stub.Secret = _Named
    return stub


def load_modal_app():
    """``modal_app`` with a stub ``modal`` when the real one is absent; the module is cached after the first call."""
    try:
        import modal  # noqa: F401  (only to know whether the real package is installed)
    except ImportError:
        sys.modules.setdefault("modal", _stub_modal())
    return importlib.import_module("modal_app")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_prepared(
    root,
    *,
    max_length=32768,
    preparation_id="prep-1",
    marker_id=None,
    revision="default",
    hf_dataset=True,
    limit=None,
    dropped=0,
    longest=None,
):
    """A prepared split as ``prepare_data.py`` writes it: both JSONLs, ``hf_dataset/``, the length report."""
    prepared = pathlib.Path(root) / "sft_prepared"
    (prepared / "hf_dataset").mkdir(parents=True)
    (prepared / "hf_dataset" / "train").mkdir()
    (prepared / "hf_dataset" / "train" / "data-00000.arrow").write_bytes(b"arrow-train")
    (prepared / "train.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    (prepared / "validation.jsonl").write_text('{"id": "c"}\n', encoding="utf-8")
    (prepared / "hf_dataset" / "preparation_id.txt").write_text(
        (marker_id if marker_id is not None else preparation_id) + "\n", encoding="utf-8"
    )
    report = {
        "max_length": max_length,
        "kept": {"train": 2, "validation": 1},
        "dropped": {"train": [{"id": f"d{index}", "tokens": max_length + 1} for index in range(dropped)]},
        "report": {"overall": {"count": 3 + dropped, "max": longest if longest is not None else max_length - 8}},
        "tokenizer": "fake",
        "hf_dataset": hf_dataset,
        "preparation_id": preparation_id,
        "hf_dataset_sha256": {"train/data-00000.arrow": hashlib.sha256(b"arrow-train").hexdigest()},
        "split_sha256": {
            "train": _sha256(prepared / "train.jsonl"),
            "validation": _sha256(prepared / "validation.jsonl"),
        },
    }
    if revision == "default":
        revision = load_modal_app().DATASET_REVISION
    if revision is not None:
        report["source_revision"] = revision
    if limit is not None:
        report["limit"] = limit
    report_file = prepared / "length_report.json"
    report_file.write_text(json.dumps(report), encoding="utf-8")
    return prepared, report_file, report


def write_run(root, evals, saved_steps, global_step=None):
    """A Halo run dir: ``checkpoint-<step>`` directories whose ``trainer_state.json`` carries the eval history."""
    run_dir = pathlib.Path(root) / "lora-v1"
    history = [
        {"step": step, "loss": 1.0} for step in range(1, (saved_steps[-1] if saved_steps else 1) + 1)
    ]
    history += [{"step": step, "eval_loss": loss} for step, loss in evals]
    history.sort(key=lambda entry: entry["step"])
    for step in saved_steps:
        checkpoint = run_dir / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        state = {"global_step": global_step if global_step is not None else step, "log_history": history}
        (checkpoint / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    return run_dir


# --- attempt bookkeeping (#1, #3) ------------------------------------------
def test_attempt_dirs_are_unique_and_refuse_anything_but_a_name():
    modal_app = load_modal_app()
    first, second = modal_app.new_attempt_id(), modal_app.new_attempt_id()

    assert first != second
    # Timestamp, a dash, and a random suffix: sortable per run, unique inside one second.
    assert len(first) == len("20261207T101112Z-0123abcd")
    assert modal_app.attempt_dir("/checkpoints/_attempts/lora-v1", first) == (
        pathlib.Path("/checkpoints/_attempts/lora-v1") / first
    )
    for bad in ("", "..", "a/b", "../escape"):
        try:
            modal_app.attempt_dir("/checkpoints/_attempts/lora-v1", bad)
        except ValueError:
            pass
        else:  # pragma: no cover - the assertion is the point
            raise AssertionError(f"attempt id {bad!r} was accepted")


def test_run_names_stay_one_directory_under_checkpoints():
    modal_app = load_modal_app()

    assert modal_app.validate_run_name("lora-v1") == "lora-v1"
    for bad in ("", "..", "../lora-v1", "/checkpoints/lora-v1", "_attempts"):
        try:
            modal_app.validate_run_name(bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"run name {bad!r} was accepted")


def test_a_fresh_train_refuses_a_used_output_dir_but_a_resume_passes(tmp_path):
    modal_app = load_modal_app()
    run_dir = tmp_path / "lora-v1"

    modal_app.require_empty_output_dir(run_dir)  # absent: fine
    run_dir.mkdir()
    modal_app.require_empty_output_dir(run_dir)  # empty: fine

    (run_dir / "checkpoint-25").mkdir()
    try:
        modal_app.require_empty_output_dir(run_dir)
    except ValueError as error:
        assert "checkpoint-25" in str(error) and "--resume" in str(error)
    else:  # pragma: no cover
        raise AssertionError("a fresh train into a used output_dir was accepted")
    modal_app.require_empty_output_dir(run_dir, resume="checkpoint-25")


# --- config builders (#3, #15) ---------------------------------------------
def test_both_stages_build_their_config_outside_the_halo_output_dir(tmp_path):
    modal_app = load_modal_app()
    base = {"dataset": ["original"], "max_length": 16384, "output_dir": "/checkpoints/ft-nemotron-sft"}
    attempt = tmp_path / "_attempts" / "lora-v1" / "20261207T101112Z-0123abcd"

    memtest_run = attempt / "run"
    memtest = modal_app.memtest_config(base, "/data/sft_prepared/hf_dataset", 32768, 4, memtest_run)
    assert memtest["output_dir"] == str(memtest_run)
    assert memtest["dataset"] == ["/data/sft_prepared/hf_dataset"]
    assert memtest["max_length"] == 32768 and memtest["max_steps"] == 4
    assert memtest["eval_strategy"] == "no" and memtest["report_to"] == "none"
    assert memtest["enable_efficiency_metrics"] is True
    assert memtest["save_steps"] == 4 and memtest["save_total_limit"] == 1
    assert base["output_dir"] == "/checkpoints/ft-nemotron-sft"  # the recipe is not mutated

    train = modal_app.train_config(base, "/data/sft_prepared/hf_dataset", 32768, "lora-v1", "/checkpoints/lora-v1")
    assert train["output_dir"] == "/checkpoints/lora-v1"
    assert train["run_name"] == "lora-v1"
    assert "resume_from_checkpoint" not in train
    resumed = modal_app.train_config(
        base, "/data/sft_prepared/hf_dataset", 32768, "lora-v1", "/checkpoints/lora-v1", "checkpoint-25"
    )
    assert resumed["resume_from_checkpoint"] == "checkpoint-25"
    assert modal_app.MODEL_REVISION == train["model_revision"]


def test_the_memtest_refuses_a_step_count_that_cannot_be_timed(tmp_path):
    modal_app = load_modal_app()
    try:
        modal_app.memtest_config({}, "/data/x", 32768, 0, tmp_path / "run")
    except ValueError as error:
        assert "steps" in str(error)
    else:  # pragma: no cover
        raise AssertionError("steps=0 was accepted")


# --- prepared-dataset verification (#11) -----------------------------------
def test_the_prepared_split_is_recorded_with_its_preparation_id_and_hashes(tmp_path):
    modal_app = load_modal_app()
    prepared, _, report = write_prepared(tmp_path)

    info = modal_app.prepared_dataset_info(32768, prepared_dir=prepared)

    assert info["hf_dataset"] == str(prepared / "hf_dataset")
    assert info["preparation_id"] == "prep-1"
    assert info["split_sha256"] == report["split_sha256"]
    assert info["source_revision"] == modal_app.DATASET_REVISION
    assert info["prepared_max_length"] == 32768
    assert info["hf_dataset_sha256"] == report["hf_dataset_sha256"]


def test_a_missing_source_revision_is_refused(tmp_path):
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path, revision=None)
    with pytest.raises(ValueError, match="no source revision"):
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)


def test_changed_or_unhashed_arrow_files_are_refused(tmp_path):
    """The JSONL hashes do not cover hf_dataset/, which is what Halo reads."""
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path / "changed")
    (prepared / "hf_dataset" / "train" / "data-00000.arrow").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Arrow files"):
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)

    extra, _, _ = write_prepared(tmp_path / "extra")
    (extra / "hf_dataset" / "train" / "data-00001.arrow").write_bytes(b"more")
    with pytest.raises(ValueError, match="Arrow files"):
        modal_app.prepared_dataset_info(32768, prepared_dir=extra)

    unhashed, report_file, report = write_prepared(tmp_path / "unhashed")
    del report["hf_dataset_sha256"]
    report_file.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="hf_dataset_sha256"):
        modal_app.prepared_dataset_info(32768, prepared_dir=unhashed)


def test_a_report_without_the_saved_tree_is_refused(tmp_path):
    """`--no-save-to-disk` writes JSONL and a report but no hf_dataset: the run would read a stale tree."""
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path, hf_dataset=False)

    try:
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)
    except ValueError as error:
        assert "hf_dataset" in str(error)
    else:  # pragma: no cover
        raise AssertionError("a report without hf_dataset was accepted")


def test_a_tree_from_another_preparation_is_refused(tmp_path):
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path, preparation_id="prep-1", marker_id="prep-0")

    try:
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)
    except ValueError as error:
        assert "prep-0" in str(error) and "prep-1" in str(error)
    else:  # pragma: no cover
        raise AssertionError("a tree from another preparation was accepted")


def test_rows_changed_after_they_were_measured_are_refused(tmp_path):
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path)
    (prepared / "train.jsonl").write_text('{"id": "other"}\n', encoding="utf-8")

    try:
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)
    except ValueError as error:
        assert "split_sha256" in str(error) or "records" in str(error)
    else:  # pragma: no cover
        raise AssertionError("a report whose split hash no longer matches was accepted")


def test_a_split_measured_from_another_revision_is_refused(tmp_path):
    modal_app = load_modal_app()
    prepared, _, _ = write_prepared(tmp_path, revision="0" * 40)

    try:
        modal_app.prepared_dataset_info(32768, prepared_dir=prepared)
    except ValueError as error:
        assert modal_app.DATASET_REVISION in str(error)
    else:  # pragma: no cover
        raise AssertionError("a split from another revision was accepted")


def test_a_partial_or_stale_ceiling_is_refused(tmp_path):
    modal_app = load_modal_app()
    partial, _, _ = write_prepared(tmp_path / "partial", limit=200)
    try:
        modal_app.prepared_dataset_info(32768, prepared_dir=partial)
    except ValueError as error:
        assert "--limit" in str(error)
    else:  # pragma: no cover
        raise AssertionError("a --limit report was accepted")

    stale, _, _ = write_prepared(tmp_path / "stale", max_length=16384)
    try:
        modal_app.prepared_dataset_info(32768, exact=True, prepared_dir=stale)
    except ValueError as error:
        assert "16384" in str(error)
    else:  # pragma: no cover
        raise AssertionError("data filtered at another ceiling was accepted")


# --- best-checkpoint selection (#2) ---------------------------------------
def test_the_best_evaluation_names_its_checkpoint(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, evals=[(25, 0.9), (50, 0.7), (75, 0.8)], saved_steps=[25, 50, 75])

    best = modal_app.select_best_checkpoint(run_dir)

    assert best["best_step"] == 50
    assert best["best_eval_loss"] == 0.7
    assert best["best_checkpoint"] == str(run_dir / "checkpoint-50")
    assert best["saved_steps"] == [25, 50, 75]
    assert best["eval_loss_by_step"] == {"25": 0.9, "50": 0.7, "75": 0.8}
    assert modal_app.last_global_step(run_dir) == 75


def test_a_best_step_whose_checkpoint_rotated_away_says_so(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, evals=[(25, 0.9), (50, 0.5), (75, 0.8)], saved_steps=[75])

    best = modal_app.select_best_checkpoint(run_dir)

    assert best["best_step"] == 50 and best["best_checkpoint"] is None
    assert "save_total_limit" in best["reason"]


def test_a_run_without_evaluations_reports_a_reason(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, evals=[], saved_steps=[4])

    best = modal_app.select_best_checkpoint(run_dir)

    assert best["best_step"] is None and "eval_loss" in best["reason"]
    assert modal_app.last_global_step(run_dir) == 4


def test_a_run_without_a_checkpoint_has_no_completed_step(tmp_path):
    modal_app = load_modal_app()
    (tmp_path / "run").mkdir()

    assert modal_app.select_best_checkpoint(tmp_path / "run")["best_step"] is None
    assert modal_app.last_global_step(tmp_path / "run") is None


# --- memory-test metrics (#12) --------------------------------------------
def test_peak_memory_is_per_rank_or_explicitly_unavailable():
    modal_app = load_modal_app()

    unavailable = modal_app.peak_memory_per_rank([])
    assert unavailable["mib"] == "unavailable" and unavailable["reason"]

    samples = [[100, 200], [150, 180], [120, 210]]
    assert modal_app.peak_memory_per_rank(samples)["mib"] == [150, 210]

    ragged = modal_app.peak_memory_per_rank([[100, 200], [150]])
    assert ragged["mib"] == [150] and "lower bound" in ragged["reason"]


def test_tokens_per_second_is_read_from_the_console_or_says_why():
    modal_app = load_modal_app()

    # Halo adds these after the Trainer stored its log entry, so the trainer state alone never has them.
    missing = modal_app.efficiency_summary([{"step": 1, "loss": 1.0}])
    assert missing["tokens_per_second_per_gpu"] == "unavailable" and "trainer_state.json lacks them" in missing["reason"]

    console = "\n".join(
        [
            "{'loss': 1.0, 'epoch': 0.1}",
            "{'loss': 0.9, 'avg_step_time_seconds': 8.0, 'avg_tokens_per_second': 500.0, "
            "'avg_cluster_tokens_per_second': 4000.0, 'training_peak_allocated_gb': 60.0}",
            "{'loss': 0.8, 'avg_step_time_seconds': 7.5, 'avg_tokens_per_second': 512.5, "
            "'avg_cluster_tokens_per_second': 4100.0, 'training_peak_allocated_gb': 61.2}",
        ]
    )
    logged = modal_app.efficiency_summary([], console)
    # avg_tokens_per_second is per GPU; the cluster rate is the other key (8x apart on 8 GPUs).
    assert logged["tokens_per_second_per_gpu"] == 512.5
    assert logged["tokens_per_second_cluster"] == 4100.0
    assert logged["step_time_seconds"] == 7.5 and logged["training_peak_allocated_gb"] == 61.2
    assert logged["logged_steps"] == 2 and "console" in logged["source"]
    assert modal_app.efficiency_summary([], "nothing here")["tokens_per_second_per_gpu"] == "unavailable"


def test_the_sequence_width_is_recorded_and_a_row_over_the_ceiling_raises():
    modal_app = load_modal_app()
    report = {"max_length": 32768, "dropped": {}, "report": {"overall": {"max": 32760}}}

    width = modal_app.sequence_width_check(report, 32768)
    assert width["declared_max_length"] == 32768
    assert width["processed_width_per_rank_bound"] == 32768 and "bound" in width["processed_width_kind"]
    assert "processed_width_per_rank" not in width
    assert width["longest_measured_tokens"] == 32760
    assert width["rows_dropped_over_ceiling"] == 0
    # Halo records no processed batch width, so the report says so instead of leaving the field empty.
    assert width["observed"] == "unavailable" and width["reason"]
    assert modal_app.sequence_width_check(report, 32768, per_device_batch_size=2)["processed_width_per_rank_bound"] == 65536

    # Rows wider than the ceiling mean the data was filtered at another width, which the run cannot honour.
    try:
        modal_app.sequence_width_check({"dropped": {}, "report": {"overall": {"max": 40000}}}, 32768)
    except ValueError as error:
        assert "40000" in str(error)
    else:  # pragma: no cover
        raise AssertionError("rows wider than max_length were accepted")

    # With dropped rows recorded, the overall max is a dropped one and cannot be held against the kept rows.
    modal_app.sequence_width_check(
        {"dropped": {"train": [{"tokens": 40000}]}, "report": {"overall": {"max": 40000}}}, 32768
    )


def test_trial_rows_wider_than_the_width_are_refused_before_training():
    """A 131072 preparation with a 32768 trial: the check must be callable (and fail) before torchrun starts."""
    modal_app = load_modal_app()
    report = {"max_length": 131072, "dropped": {"train": [], "validation": []},
              "report": {"overall": {"max": 126691}}}
    with pytest.raises(ValueError, match="rerun `--stage size --max-length 32768`"):
        modal_app.sequence_width_check(report, 32768)
    source = (SFT_DIR / "modal_app.py").read_text(encoding="utf-8")
    memory_test = source[source.index("def memory_test"):source.index("def train(")]
    assert memory_test.index("sequence_width_check(") < memory_test.index("_run_torchrun(")


# --- selection, resume and locking ------------------------------------------
def test_a_nan_eval_loss_never_wins_and_no_finite_loss_has_no_best(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, [(1, float("nan")), (2, 0.9), (3, float("inf")), (4, 1.1)], [4])
    best = modal_app.select_best_checkpoint(run_dir)
    assert best["best_step"] == 2 and best["best_eval_loss"] == 0.9

    all_nan = write_run(tmp_path / "nan", [(1, float("nan")), (2, float("nan"))], [2])
    result = modal_app.select_best_checkpoint(all_nan)
    assert result["best_step"] is None and "finite" in result["reason"]


def test_progress_is_read_from_the_newest_checkpoint_that_has_a_state(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, [(10, 0.8)], [10, 20])
    (run_dir / "checkpoint-30").mkdir()  # a save the kill cut short: no trainer_state.json
    (run_dir / "checkpoint-30" / "model.safetensors").write_bytes(b"")
    assert modal_app.last_global_step(run_dir) == 20
    assert modal_app.select_best_checkpoint(run_dir)["best_step"] == 10
    (run_dir / "checkpoint-20" / "trainer_state.json").write_text("{ cut", encoding="utf-8")
    assert modal_app.last_global_step(run_dir) == 10


def test_resume_is_resolved_against_the_run_dir(tmp_path):
    modal_app = load_modal_app()
    run_dir = write_run(tmp_path, [], [25])
    assert modal_app.resolve_resume(run_dir, "checkpoint-25") == str((run_dir / "checkpoint-25").resolve())
    assert modal_app.resolve_resume(run_dir, str(run_dir / "checkpoint-25")) == str((run_dir / "checkpoint-25").resolve())
    assert modal_app.resolve_resume(run_dir, "") == ""
    for bad in ("checkpoint-26", "../elsewhere", "lora-v1", "checkpoint-x"):
        with pytest.raises((ValueError, FileNotFoundError)):
            modal_app.resolve_resume(run_dir, bad)
    (run_dir / "checkpoint-30").mkdir()
    with pytest.raises(FileNotFoundError, match="trainer_state"):
        modal_app.resolve_resume(run_dir, "checkpoint-30")


def test_a_second_attempt_on_one_run_name_is_refused_until_the_first_releases(tmp_path):
    modal_app = load_modal_app()
    lock = modal_app.acquire_run_lock(tmp_path / "run-a", "attempt-1")
    with pytest.raises(ValueError, match="attempt-1"):
        modal_app.acquire_run_lock(tmp_path / "run-a", "attempt-2")
    modal_app.release_run_lock(lock)
    assert modal_app.acquire_run_lock(tmp_path / "run-a", "attempt-2").read_text().strip() == "attempt-2"
