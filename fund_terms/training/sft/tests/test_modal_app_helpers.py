"""Unit tests for ``modal_app.py``'s pure helpers.

Modal is replaced by a stub, so nothing here needs a Modal account, a GPU or the network: the helpers are the
arithmetic and the file checks the jobs do, and the jobs themselves only add torchrun and the volumes.
"""
import hashlib
import importlib
import json
import pathlib
import re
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
            "{'loss': 0.9, 'epoch': 0.2, 'avg_step_time_seconds': 8.0, 'avg_tokens_per_second': 500.0, "
            "'avg_cluster_tokens_per_second': 4000.0, 'training_peak_allocated_gb': 60.0}",
            "{'loss': 0.8, 'epoch': 0.3, 'avg_step_time_seconds': 7.5, 'avg_tokens_per_second': 512.5, "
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

    # With dropped rows recorded, the overall max is a dropped one and cannot be held against the kept rows, so the
    # report must say which retained row is the longest.
    modal_app.sequence_width_check(
        {"dropped": {"train": [{"tokens": 40000}]}, "longest_kept": 30000, "report": {"overall": {"max": 40000}}}, 32768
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


# --- round-3 review fixes ---------------------------------------------------
# A real Halo SFT console line: tqdm prefix, then HF's console callback dict, whose floats are quoted strings.
_REAL_LINE = (
    "  4%|▍         | 3/24 [00:03<00:28,  1.23s/it]                                              "
    "{'loss': '11.76', 'grad_norm': '2.471', 'learning_rate': '5e-05', 'parallelism/dp_size': 1, "
    "'num_attended_tokens_seen': '1.079e+04', 'epoch': 'EPOCH', 'avg_step_time_seconds': '7.5', "
    "'avg_tokens_per_second': '512.5', 'avg_cluster_tokens_per_second': '4.1e+03', "
    "'training_peak_allocated_gb': '61.2'}"
)
_SUMMARY_LINE = (
    "                                               {'train_runtime': '19.16', 'train_loss': '11.66', "
    "'avg_step_time_seconds': '7.5', 'avg_tokens_per_second': '512.5', 'avg_cluster_tokens_per_second': '4.1e+03', "
    "'training_peak_allocated_gb': '61.2', 'epoch': '0.1250'}"
)


def test_tokens_per_second_reads_quoted_values_and_scientific_notation():
    modal_app = load_modal_app()
    logged = modal_app.efficiency_summary([], _REAL_LINE.replace("EPOCH", "0.1250"))
    assert logged["tokens_per_second_per_gpu"] == 512.5
    assert logged["tokens_per_second_cluster"] == 4100.0
    assert logged["step_time_seconds"] == 7.5 and logged["training_peak_allocated_gb"] == 61.2


def test_logged_steps_counts_distinct_steps_not_the_final_summary_repeat():
    modal_app = load_modal_app()
    console = "\n".join([_REAL_LINE.replace("EPOCH", "0.1250"), _REAL_LINE.replace("EPOCH", "0.1667"), _SUMMARY_LINE.replace("0.1250", "0.1667")])
    assert modal_app.efficiency_summary([], console)["logged_steps"] == 2
    history = [{"step": 3, "avg_tokens_per_second": 1.0}, {"step": 3, "avg_tokens_per_second": 1.0},
               {"step": 4, "avg_tokens_per_second": 2.0}]
    assert modal_app.efficiency_summary(history)["logged_steps"] == 2


def test_the_width_check_uses_the_longest_retained_row_even_when_rows_were_dropped():
    modal_app = load_modal_app()
    report = {"dropped": {"train": [{"tokens": 200000}]}, "longest_kept": 126000,
              "report": {"overall": {"max": 200000}}}
    with pytest.raises(ValueError, match="126000"):
        modal_app.sequence_width_check(report, 32768)
    ok = {"dropped": {"train": [{"tokens": 200000}]}, "longest_kept": 32000, "report": {"overall": {"max": 200000}}}
    assert modal_app.sequence_width_check(ok, 32768)["longest_measured_tokens"] == 32000


def _fake_train_env(monkeypatch, tmp_path, fake_torchrun):
    import yaml

    modal_app = load_modal_app()
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"max_length": 1}), encoding="utf-8")

    class Volume:
        def commit(self):
            pass

    monkeypatch.setattr(modal_app, "ATTEMPTS_DIR", tmp_path / "_attempts")
    monkeypatch.setattr(modal_app, "_config_path", lambda: base)
    monkeypatch.setattr(modal_app, "checkpoints", Volume())
    monkeypatch.setattr(modal_app, "data", Volume())
    monkeypatch.setattr(modal_app, "_run_torchrun", lambda config, log=None: fake_torchrun(yaml.safe_load(config.read_text())))
    return modal_app


def _info():
    return {"source_revision": "r", "preparation_id": "p", "split_sha256": {}, "hf_dataset_sha256": {}}


def test_each_attempt_writes_its_own_output_dir_and_resume_names_its_source(tmp_path, monkeypatch):
    import shutil

    seen = []

    def torchrun(config):
        seen.append(config)
        shutil.copytree(write_run(tmp_path / f"src{len(seen)}", [(25, 0.5)], [25]), config["output_dir"])

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    docs = (SFT_DIR / "README.md").read_text(encoding="utf-8")
    example = re.search(r"`--resume ([a-z0-9]+/checkpoint-25)`", docs)
    assert example is not None
    source = example[1]
    first = modal_app._train_locked(32768, "lora-v1", "", _info(), "/prepared", run_root, source.split("/")[0])
    second = modal_app._train_locked(32768, "lora-v1", "", _info(), "/prepared", run_root, "a2")
    assert seen[0]["output_dir"] != seen[1]["output_dir"]
    assert pathlib.Path(seen[0]["output_dir"]).parent == run_root and first["completed"] and second["completed"]
    resumed = modal_app._train_locked(32768, "lora-v1", source, _info(), "/prepared", run_root, "a3")
    assert seen[2]["resume_from_checkpoint"] == str((run_root / source).resolve())
    assert seen[2]["output_dir"] == str(run_root / "a3") and resumed["completed"]


def test_a_rotated_away_best_checkpoint_does_not_complete_the_run(tmp_path, monkeypatch):
    import shutil

    def torchrun(config):
        shutil.copytree(write_run(tmp_path / "src", [(25, 0.9), (50, 0.5), (75, 0.8)], [75]), config["output_dir"])

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    with pytest.raises(RuntimeError, match="save_total_limit"):
        modal_app._train_locked(32768, "lora-v1", "", _info(), "/prepared", tmp_path / "ckpt" / "lora-v1", "a1")
    run_json = json.loads((tmp_path / "_attempts" / "lora-v1" / "a1" / "RUN.json").read_text())
    assert run_json["completed"] is False and "save_total_limit" in run_json["failure"]


# --- round-4 review fixes ---------------------------------------------------
def _attempt(run_root, attempt_id, evals, saved_steps):
    run_dir = write_run(run_root / "_tmp" / attempt_id, evals, saved_steps)
    target = run_root / attempt_id
    shutil_move(run_dir, target)
    return target


def shutil_move(src, dst):
    import shutil

    shutil.move(str(src), str(dst))


def test_best_checkpoint_is_searched_in_the_resume_chain_up_to_each_fork_step(tmp_path):
    # g1 saved 10, 20, 30; g2 resumed g1@20 and saved 40; c resumed g2@40 and saved 50. A step <= 20 lives in g1, steps
    # 21..40 in g2, and g1's checkpoint-30 (made after the fork, never part of c's weights) is no candidate.
    modal_app = load_modal_app()
    root = tmp_path / "lora-v1"
    g1 = _attempt(root, "g1", [(10, 0.9)], [10, 20, 30])
    g2 = _attempt(root, "g2", [], [40])
    c = _attempt(root, "c", [(10, 0.4), (30, 0.8), (50, 0.9)], [50])
    chain = [(g2, 40), (g1, 20)]
    best = modal_app.select_best_checkpoint(c, ancestors=chain)
    assert best["best_step"] == 10 and best["best_checkpoint"] == str(g1 / "checkpoint-10")
    c2 = _attempt(root, "c2", [(30, 0.1), (50, 0.9)], [50])
    best = modal_app.select_best_checkpoint(c2, ancestors=chain)  # step 30 exists only in g1 after the fork
    assert best["best_step"] == 30 and best["best_checkpoint"] is None and "no saved checkpoint" in best["reason"]
    # a checkpoint the nearest ancestor holds wins over a farther one
    g2b = _attempt(root, "g2b", [], [15, 40])
    c3 = _attempt(root, "c3", [(15, 0.1)], [50])
    assert modal_app.select_best_checkpoint(c3, ancestors=[(g2b, 40), (g1, 20)])["best_checkpoint"] == str(g2b / "checkpoint-15")


def test_the_resume_chain_is_read_from_each_attempts_run_json(tmp_path):
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    for attempt_id, source in (("g1", None), ("g2", {"attempt_id": "g1", "step": 20})):
        (attempts / attempt_id).mkdir(parents=True)
        (attempts / attempt_id / "RUN.json").write_text(json.dumps({"resume_source": source}), encoding="utf-8")
    chain = modal_app.resume_chain(attempts, root, {"attempt_id": "g2", "step": 40})
    assert chain == [(root / "g2", 40), (root / "g1", 20)]
    assert modal_app.resume_chain(attempts, root, None) == []
    # a later fork step of an ancestor never widens what an earlier fork allows
    (attempts / "g1" / "RUN.json").write_text(json.dumps({"resume_source": {"attempt_id": "g0", "step": 99}}), encoding="utf-8")
    assert modal_app.resume_chain(attempts, root, {"attempt_id": "g2", "step": 40})[-1] == (root / "g0", 20)


def test_each_attempt_records_its_resume_source_in_run_json(tmp_path, monkeypatch):
    import shutil

    def torchrun(config):
        started = json.loads((tmp_path / "_attempts" / "lora-v1" / "a2" / "RUN.json").read_text()) if (tmp_path / "_attempts" / "lora-v1" / "a2").exists() else None
        if started is not None: seen_early.append(started["resume_source"])
        shutil.copytree(write_run(tmp_path / f"src{len(seen_early)}{config['output_dir'][-2:]}", [(25, 0.5)], [25]), config["output_dir"])

    seen_early = []
    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    first = modal_app._train_locked(32768, "lora-v1", "", _info(), "/prepared", run_root, "a1")
    assert first["resume_source"] is None
    resumed = modal_app._train_locked(32768, "lora-v1", "a1/checkpoint-25", _info(), "/prepared", run_root, "a2")
    assert resumed["resume_source"] == {"attempt_id": "a1", "step": 25}
    assert seen_early == [{"attempt_id": "a1", "step": 25}]  # written before training, so a killed attempt keeps its chain
    stored = json.loads((tmp_path / "_attempts" / "lora-v1" / "a2" / "RUN.json").read_text())
    assert stored["resume_source"] == {"attempt_id": "a1", "step": 25}


def test_a_report_without_longest_kept_is_refused_when_rows_were_dropped():
    modal_app = load_modal_app()
    legacy = {"dropped": {"train": [{"tokens": 200000}]}, "report": {"overall": {"max": 200000}}}
    with pytest.raises(ValueError, match="longest_kept"):
        modal_app.sequence_width_check(legacy, 32768)
    # nothing dropped: the overall maximum is still the longest row
    assert modal_app.sequence_width_check({"dropped": {}, "report": {"overall": {"max": 100}}}, 32768)["longest_measured_tokens"] == 100


def test_summary_records_are_not_steps_and_each_step_counts_once():
    modal_app = load_modal_app()
    step = lambda epoch: _REAL_LINE.replace("EPOCH", epoch)
    # a summary line (train_runtime) is no step, and neither is a line without an epoch to tell it from another
    no_epoch = _REAL_LINE.replace("'epoch': 'EPOCH', ", "")
    console = "\n".join([step("0.1250"), no_epoch, step("0.1250"), step("0.1667"), _SUMMARY_LINE.replace("0.1250", "0.2000")])
    summary = modal_app.efficiency_summary([], console)
    assert summary["logged_steps"] == 2
    only_summary = modal_app.efficiency_summary([], _SUMMARY_LINE)
    assert only_summary["tokens_per_second_per_gpu"] == "unavailable"
    history = [{"step": 3, "avg_tokens_per_second": 1.0}, {"train_runtime": 9.0, "avg_tokens_per_second": 1.0, "step": 4},
               {"avg_tokens_per_second": 2.0}]
    assert modal_app.efficiency_summary(history)["logged_steps"] == 1


# --- round-5 review fixes ---------------------------------------------------
def _run_json(attempts, directory, **fields):
    (attempts / directory).mkdir(parents=True, exist_ok=True)
    (attempts / directory / "RUN.json").write_text(json.dumps(fields), encoding="utf-8")


def test_resume_chain_stops_at_an_ancestor_made_from_other_data_or_width(tmp_path):
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    same = {"preparation_id": "p", "split_sha256": {"validation": "v"}, "hf_dataset_sha256": {}, "max_length": 32768, "model_revision": "m"}
    _run_json(attempts, "g1", resume_source=None, **same)
    _run_json(attempts, "g2", resume_source={"attempt_id": "g1", "step": 20}, **same)
    source = {"attempt_id": "g2", "step": 40}
    assert modal_app.resume_chain(attempts, root, source, identity=same) == [(root / "g2", 40), (root / "g1", 20)]
    for key, value in (("preparation_id", "other"), ("split_sha256", {"validation": "x"}), ("max_length", 16384)):
        _run_json(attempts, "g1", resume_source=None, **{**same, key: value})
        assert modal_app.resume_chain(attempts, root, source, identity=same) == [(root / "g2", 40)]


def test_a_resume_from_an_attempt_made_with_other_data_is_refused(tmp_path, monkeypatch):
    import shutil

    def torchrun(config):
        shutil.copytree(write_run(tmp_path / f"src{pathlib.Path(config['output_dir']).name}", [(25, 0.5)], [25]), config["output_dir"])

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    modal_app._train_locked(32768, "lora-v1", "", _info(), "/prepared", run_root, "a1")
    with pytest.raises(ValueError, match="a1.*preparation_id|preparation_id.*a1"):
        modal_app._train_locked(32768, "lora-v1", "a1/checkpoint-25", {**_info(), "preparation_id": "q"}, "/prepared", run_root, "a2")
    with pytest.raises(ValueError, match="max_length"):
        modal_app._train_locked(16384, "lora-v1", "a1/checkpoint-25", _info(), "/prepared", run_root, "a3")


def test_a_round4_run_json_with_only_resume_from_checkpoint_keeps_the_chain(tmp_path):
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    _run_json(attempts, "g1")
    _run_json(attempts, "g2", resume_from_checkpoint=str(root / "g1" / "checkpoint-20"))
    assert modal_app.resume_chain(attempts, root, {"attempt_id": "g2", "step": 40}) == [(root / "g2", 40), (root / "g1", 20)]


def test_a_bare_legacy_resume_accepts_only_its_explicit_source_checkpoint(tmp_path):
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    legacy = write_run(tmp_path / "legacy", [(10, 0.1)], [10, 20])
    root.parent.mkdir(parents=True, exist_ok=True)
    shutil_move(legacy, root)
    chain = modal_app.resume_chain(attempts, root, {"attempt_id": None, "step": 20})
    c = _attempt(root, "c", [(10, 0.1), (50, 0.9)], [50])
    best = modal_app.select_best_checkpoint(c, ancestors=chain)
    assert best["best_step"] == 50 and best["best_checkpoint"] == str(c / "checkpoint-50")
    assert "10" not in best["eval_loss_by_step"]
    c2 = _attempt(root, "c2", [(20, 0.1), (50, 0.9)], [50])
    assert modal_app.select_best_checkpoint(c2, ancestors=chain)["best_checkpoint"] == str(root / "checkpoint-20")


# --- round-6 review fixes (#5) ----------------------------------------------
SAME = {"preparation_id": "p", "split_sha256": {"validation": "v"}, "hf_dataset_sha256": {}, "max_length": 32768, "model_revision": "m"}


def test_an_excluded_ancestors_loss_cannot_win_the_selection(tmp_path):
    # x trained on other data and holds the lowest loss (step 10); a forked from x@20 with the right data; c continued a@30.
    # Only a's checkpoint-30 and c's own steps are eligible, so step 30 wins instead of the unusable step 10.
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    _run_json(attempts, "x", resume_source=None, **{**SAME, "preparation_id": "other"})
    _run_json(attempts, "a", resume_source={"attempt_id": "x", "step": 20}, **SAME)
    _attempt(root, "x", [(10, 0.01)], [10, 20])
    _attempt(root, "a", [(10, 0.01), (30, 0.5)], [30])
    c = _attempt(root, "c", [(10, 0.01), (30, 0.5), (40, 0.6)], [40])
    chain, floor = modal_app.resume_lineage(attempts, root, {"attempt_id": "a", "step": 30}, identity=SAME)
    assert chain == [(root / "a", 30)] and floor == 20
    best = modal_app.select_best_checkpoint(c, ancestors=chain, floor=floor)
    assert best["best_step"] == 30 and best["best_checkpoint"] == str(root / "a" / "checkpoint-30")
    assert "10" not in best["eval_loss_by_step"]


def test_a_bare_legacy_source_is_held_to_the_identity_check(tmp_path):
    modal_app = load_modal_app()
    attempts, root = tmp_path / "_attempts" / "lora-v1", tmp_path / "ckpt" / "lora-v1"
    legacy = write_run(tmp_path / "legacy", [(10, 0.1)], [10, 20])
    root.parent.mkdir(parents=True, exist_ok=True)
    shutil_move(legacy, root)
    source = {"attempt_id": None, "step": 20}
    assert modal_app.resume_chain(attempts, root, source, identity=SAME) == []  # nothing records what it trained on
    (root / "RUN.json").write_text(json.dumps({**SAME, "preparation_id": "other"}), encoding="utf-8")
    assert modal_app.resume_chain(attempts, root, source, identity=SAME) == []
    (root / "RUN.json").write_text(json.dumps(SAME), encoding="utf-8")
    assert modal_app.resume_chain(attempts, root, source, identity=SAME) == [(root, 20, 20)]


def test_a_legacy_resume_without_a_record_is_refused_before_training(tmp_path, monkeypatch):
    def torchrun(config):  # pragma: no cover
        raise AssertionError("trained from an unverifiable checkpoint")

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    shutil_move(write_run(tmp_path / "legacy", [(10, 0.1)], [25]), run_root)
    with pytest.raises(ValueError, match="RUN.json"):
        modal_app._train_locked(32768, "lora-v1", "checkpoint-25", _info(), "/prepared", run_root, "a1")


def test_training_can_resume_a_verified_legacy_checkpoint_without_ranking_its_earlier_losses(tmp_path, monkeypatch):
    def torchrun(config):
        assert config["resume_from_checkpoint"] == str(run_root / "checkpoint-25")
        shutil_move(write_run(tmp_path / "resumed", [(10, 0.1), (25, 0.8), (50, 0.9)], [50]), config["output_dir"])

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    shutil_move(write_run(tmp_path / "legacy", [(10, 0.1), (25, 0.8)], [10, 25]), run_root)
    identity = {**_info(), "max_length": 32768, "model_revision": modal_app.MODEL_REVISION}
    (run_root / "RUN.json").write_text(json.dumps(identity), encoding="utf-8")
    result = modal_app._train_locked(32768, "lora-v1", "checkpoint-25", _info(), "/prepared", run_root, "a1")
    assert result["completed"]
    assert result["best_checkpoint"]["best_checkpoint"] == str(run_root / "checkpoint-25")


def test_training_resumes_a_checkpoint_owned_by_a_historical_attempt(tmp_path, monkeypatch):
    def torchrun(config):
        assert config["resume_from_checkpoint"] == str(run_root / "checkpoint-25")
        assert config["output_dir"] == str(run_root / "new")
        shutil_move(write_run(tmp_path / "resumed", [(10, 0.1), (25, 0.8), (50, 0.9)], [50]), config["output_dir"])

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    attempts = modal_app.ATTEMPTS_DIR / run_root.name
    shutil_move(write_run(tmp_path / "legacy", [(10, 0.1), (25, 0.8)], [10, 25, 50]), run_root)
    identity = {**_info(), "max_length": 32768, "model_revision": modal_app.MODEL_REVISION}
    record = {**identity, "run_name": run_root.name, "output_dir": str(run_root), "completed_global_step": 50}
    _run_json(attempts, "original", **record, attempt_id="original", resume_from_checkpoint="")
    _run_json(attempts, "continued", **record, attempt_id="continued", resume_from_checkpoint="checkpoint-25")
    _run_json(attempts, "earlier", **{**record, "completed_global_step": 10}, attempt_id="earlier", resume_from_checkpoint="")

    result = modal_app._train_locked(32768, run_root.name, "checkpoint-25", _info(), "/prepared", run_root, "new")
    assert result["completed"]
    assert result["best_checkpoint"]["best_checkpoint"] == str(run_root / "checkpoint-25")
    assert "10" not in result["best_checkpoint"]["eval_loss_by_step"]


@pytest.mark.parametrize("second_step, error", [(None, "wrong/RUN.json.*preparation_id"),
                                                (25, "ambiguous"), ("unavailable", "ambiguous")])
def test_historical_resume_requires_unique_ownership_and_matching_identity(tmp_path, monkeypatch, second_step, error):
    def torchrun(config):
        pytest.fail("trained from a checkpoint with unverified provenance")

    modal_app = _fake_train_env(monkeypatch, tmp_path, torchrun)
    run_root = tmp_path / "ckpt" / "lora-v1"
    attempts = modal_app.ATTEMPTS_DIR / run_root.name
    shutil_move(write_run(tmp_path / "legacy", [(25, 0.8)], [25]), run_root)
    record = {**_info(), "max_length": 32768, "model_revision": modal_app.MODEL_REVISION,
              "run_name": run_root.name, "output_dir": str(run_root), "resume_from_checkpoint": "",
              "completed_global_step": 25}
    _run_json(attempts, "wrong", **{**record, "preparation_id": "other"}, attempt_id="wrong")
    if second_step is not None:
        _run_json(attempts, "matching", **{**record, "completed_global_step": second_step}, attempt_id="matching")

    with pytest.raises(ValueError, match=error):
        modal_app._train_locked(32768, run_root.name, "checkpoint-25", _info(), "/prepared", run_root, "new")
    assert not (attempts / "new").exists()


def test_trackio_is_installed_at_run_time_only_when_the_config_reports_to_it():
    modal_app = load_modal_app()
    TRACKIO_PIN, _runtime_packages = modal_app.TRACKIO_PIN, modal_app._runtime_packages
    assert _runtime_packages({"report_to": "trackio"}) == [TRACKIO_PIN]
    assert _runtime_packages({"report_to": ["trackio"]}) == [TRACKIO_PIN]
    assert _runtime_packages({"report_to": "none"}) == []
    assert _runtime_packages({}) == []
