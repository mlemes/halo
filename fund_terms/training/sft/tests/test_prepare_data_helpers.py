"""Offline tests for `prepare_data.py`: a whitespace-splitting tokenizer stands in for the 30B model's.

Run from `fund_terms/training/sft`: `python -m pytest tests/test_prepare_data_helpers.py -q`.
The module is loaded flat, so the path insertion below is done here rather than in a shared conftest.
"""

import builtins
import hashlib
import json
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import prepare_data  # noqa: E402


class FakeTokenizer:
    """One token per whitespace-separated word, the case's turn contents joined by newlines."""

    name_or_path = "fake"

    def apply_chat_template(self, messages, tokenize=False):
        assert tokenize is False
        return "\n".join(message["content"] for message in messages)

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": text.split()}


def case(case_id, words, country="BR", **extra):
    """A row shaped like the dataset's: id, country, messages, and metadata fields that must survive."""
    return {
        "id": case_id,
        "split": "train",
        "country": country,
        "category": "FIDC",
        "messages": [{"role": "user", "content": " ".join(["word"] * words)}],
        **extra,
    }


def write_split(directory, split, rows):
    path = pathlib.Path(directory) / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def write_sums(directory, names):
    lines = [f"{hashlib.sha256((pathlib.Path(directory) / name).read_bytes()).hexdigest()}  {name}"
             for name in names]
    (pathlib.Path(directory) / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_count_tokens_counts_the_template_text():
    messages = [{"role": "user", "content": "a b c"}, {"role": "assistant", "content": "d"}]
    assert prepare_data.count_tokens(FakeTokenizer(), messages) == 4


def test_verify_sha256sums_returns_nothing_without_the_file(tmp_path):
    write_split(tmp_path, "train", [case("a", 1)])
    assert prepare_data.verify_sha256sums(tmp_path) == []


def test_verify_sha256sums_requires_the_file_for_a_hub_download(tmp_path):
    write_split(tmp_path, "train", [case("a", 1)])
    write_split(tmp_path, "validation", [case("b", 1)])
    with pytest.raises(FileNotFoundError, match="SHA256SUMS"):
        prepare_data.verify_sha256sums(tmp_path, only=("train.jsonl", "validation.jsonl"), required=True)


def test_prepare_requires_sha256sums_for_a_hub_source(monkeypatch, tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    monkeypatch.setattr(prepare_data, "resolve_source", lambda source, revision=None: source)
    with pytest.raises(FileNotFoundError, match="SHA256SUMS"):
        prepare_data.prepare("hf", tmp_path / "out", FakeTokenizer(), 5)
    # A local directory without SHA256SUMS stays accepted.
    assert prepare_data.prepare(source, tmp_path / "local", FakeTokenizer(), 5)["kept"] == {
        "train": 1, "validation": 1
    }


def test_verify_sha256sums_checks_every_listed_file(tmp_path):
    write_split(tmp_path, "train", [case("a", 1)])
    write_split(tmp_path, "validation", [case("b", 1)])
    write_sums(tmp_path, ["train.jsonl", "validation.jsonl"])
    assert prepare_data.verify_sha256sums(tmp_path) == ["train.jsonl", "validation.jsonl"]


def test_verify_sha256sums_names_a_mismatched_file(tmp_path):
    write_split(tmp_path, "train", [case("a", 1)])
    write_sums(tmp_path, ["train.jsonl"])
    (tmp_path / "train.jsonl").write_text("overwritten\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train.jsonl"):
        prepare_data.verify_sha256sums(tmp_path)


def test_verify_sha256sums_names_a_missing_file(tmp_path):
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  validation.jsonl\n", encoding="utf-8")
    with pytest.raises(ValueError, match="validation.jsonl"):
        prepare_data.verify_sha256sums(tmp_path)


def test_load_local_returns_both_splits_and_never_reads_test(tmp_path):
    write_split(tmp_path, "train", [case("a", 2)])
    write_split(tmp_path, "validation", [case("b", 3, country="US")])
    (tmp_path / "test.jsonl").write_text("this is not json\n", encoding="utf-8")
    rows = prepare_data.load_local(tmp_path)
    assert sorted(rows) == ["train", "validation"]
    assert [row["id"] for row in rows["train"]] == ["a"]
    assert rows["validation"][0]["country"] == "US"
    assert rows["validation"][0]["category"] == "FIDC"


def test_load_local_requires_both_splits(tmp_path):
    write_split(tmp_path, "train", [case("a", 2)])
    with pytest.raises(FileNotFoundError):
        prepare_data.load_local(tmp_path)


def test_length_report_groups_and_counts_strictly_above():
    rows = [
        {"id": "a", "split": "train", "country": "BR", "tokens": 16384},
        {"id": "b", "split": "train", "country": "BR", "tokens": 16385},
        {"id": "c", "split": "validation", "country": "US", "tokens": 49152},
    ]
    report = prepare_data.length_report(rows)
    overall = report["overall"]
    assert overall["count"] == 3
    assert overall["min"] == 16384 and overall["max"] == 49152
    assert overall["p50"] == 16385 and overall["p90"] == pytest.approx(42598.6)
    assert overall["above"] == {"16384": 2, "32768": 1, "65536": 0, "98304": 0, "131072": 0}
    assert sorted(report["groups"]) == ["train/BR", "validation/US"]
    assert report["groups"]["train/BR"]["count"] == 2
    assert report["groups"]["train/BR"]["above"]["16384"] == 1
    assert report["groups"]["validation/US"]["p99"] == pytest.approx(49152)


def test_resolve_source_returns_an_existing_directory(tmp_path):
    assert prepare_data.resolve_source(str(tmp_path)) == tmp_path


def test_resolve_source_dispatches_hf_before_a_local_directory_named_hf(monkeypatch, tmp_path):
    (tmp_path / "hf").mkdir()
    monkeypatch.chdir(tmp_path)
    fake = types.SimpleNamespace(snapshot_download=lambda **kwargs: str(tmp_path / "snapshot"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    resolved = prepare_data.resolve_source("hf")
    assert resolved == tmp_path / "snapshot" / prepare_data.HF_SUBDIR


def test_resolve_source_raises_for_a_missing_local_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a directory"):
        prepare_data.resolve_source(str(tmp_path / "typo"))


def test_resolve_source_downloads_the_pinned_hf_folder(monkeypatch, tmp_path):
    calls = []
    fake = types.SimpleNamespace(snapshot_download=lambda **kwargs: calls.append(kwargs) or str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    resolved = prepare_data.resolve_source("hf")
    assert resolved == tmp_path / prepare_data.HF_SUBDIR
    [call] = calls
    assert call["repo_id"] == "gambitech/whitecircle-halo-finance-2026"
    assert call["repo_type"] == "dataset"
    assert call["revision"] == "4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b"
    assert len(call["allow_patterns"]) == 3
    assert f"{prepare_data.HF_SUBDIR}/validation.jsonl" in call["allow_patterns"]
    assert not any(name.endswith("test.jsonl") for name in call["allow_patterns"])


def test_prepare_keeps_rows_at_the_limit_and_drops_the_longer_ones(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 5), case("c", 6, country="US")])
    write_split(source, "validation", [case("d", 5)])
    write_sums(source, ["train.jsonl", "validation.jsonl"])
    out = tmp_path / "out"

    report = prepare_data.prepare(source, out, FakeTokenizer(), 5)

    assert (report["max_length"], report["kept"], report["tokenizer"]) == (5, {"train": 2, "validation": 1}, "fake")
    assert report["dropped"] == {"train": [{"id": "c", "country": "US", "tokens": 6}], "validation": []}
    # The report is over every row, before dropping.
    assert report["report"]["overall"]["count"] == 4
    assert report["report"]["groups"]["train/US"]["max"] == 6
    kept = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in kept] == ["a", "b"]
    assert kept[1]["messages"][0]["content"] == "word word word word word"
    validation_lines = (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in validation_lines] == ["d"]
    written = json.loads((out / "length_report.json").read_text(encoding="utf-8"))
    assert written["report"]["overall"]["above"]["32768"] == 0
    assert "limit" not in written


def test_prepare_keeps_every_field_and_non_ascii_text(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1, ruleset_id="br-fidc-2026", note="ção")])
    write_split(source, "validation", [case("b", 1)])
    out = tmp_path / "out"

    prepare_data.prepare(source, out, FakeTokenizer(), 5, report_path=tmp_path / "report.json")

    row = json.loads((out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["ruleset_id"] == "br-fidc-2026" and row["split"] == "train"
    assert "ção" in (out / "train.jsonl").read_text(encoding="utf-8")
    assert (tmp_path / "report.json").is_file()
    assert not (out / "length_report.json").exists()


def install_fake_datasets(monkeypatch):
    """A minimal `datasets` stand-in that records what `save_to_disk` receives."""
    saved = []

    class FakeDataset:
        def __init__(self, path, rows):
            self.path = pathlib.Path(path).name
            self.rows = rows

        @classmethod
        def from_json(cls, path):
            rows = [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            return cls(path, rows)

    class FakeDatasetDict(dict):
        def save_to_disk(self, path):
            saved.append((pathlib.Path(path), dict(self)))

    fake = types.SimpleNamespace(Dataset=FakeDataset, DatasetDict=FakeDatasetDict)
    monkeypatch.setitem(sys.modules, "datasets", fake)
    return saved


def test_prepare_saves_a_dataset_dict_of_both_splits(tmp_path, monkeypatch):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 5)])
    write_split(source, "validation", [case("c", 4, country="US")])
    saved = install_fake_datasets(monkeypatch)

    prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5, save_to_disk=True)

    [(path, splits)] = saved
    assert path == tmp_path / "out" / prepare_data.SAVED_DATASET_DIR
    assert sorted(splits) == ["train", "validation"]
    assert splits["train"].path == "train.jsonl"
    assert [row["id"] for row in splits["train"].rows] == ["a", "b"]
    assert splits["validation"].rows[0]["country"] == "US"


def test_prepare_requires_datasets_only_when_saving(tmp_path, monkeypatch):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 3)])
    monkeypatch.setitem(sys.modules, "datasets", None)

    # The default path needs no `datasets` import at all.
    prepare_data.prepare(source, tmp_path / "offline", FakeTokenizer(), 5)
    with pytest.raises(ImportError, match="datasets.*--no-save-to-disk"):
        prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5, save_to_disk=True)


def test_prepare_round_trips_through_a_real_dataset_dict(tmp_path):
    datasets = pytest.importorskip("datasets")
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 4, note="only this row has a note")])
    write_split(source, "validation", [case("c", 5, country="US")])
    out = tmp_path / "out"

    prepare_data.prepare(source, out, FakeTokenizer(), 5, save_to_disk=True)

    loaded = datasets.load_from_disk(str(out / prepare_data.SAVED_DATASET_DIR))
    assert sorted(loaded) == ["train", "validation"]
    assert loaded["train"]["id"] == ["a", "b"]
    assert loaded["train"][0]["messages"] == [{"role": "user", "content": "word word word"}]
    assert loaded["train"][1]["note"] == "only this row has a note"
    assert loaded["validation"][0]["country"] == "US"


def test_prepare_raises_when_a_split_would_be_empty(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 9)])
    with pytest.raises(ValueError, match="validation"):
        prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5)


def test_prepare_limit_measures_only_the_first_rows(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 9)])
    write_split(source, "validation", [case("c", 4)])
    report = prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5, limit=1)
    assert report["limit"] == 1
    assert report["report"]["overall"]["count"] == 2          # the second train row is never measured
    assert report["kept"] == {"train": 1, "validation": 1}
    assert report["dropped"] == {"train": [], "validation": []}


def test_prepare_refuses_to_write_over_the_source(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    with pytest.raises(ValueError, match="another directory"):
        prepare_data.prepare(source, source, FakeTokenizer(), 5)


def test_prepare_refuses_a_report_path_that_aliases_an_input_split(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    before = (source / "train.jsonl").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="somewhere else"):
        prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5,
                             report_path=source / "train.jsonl")
    assert (source / "train.jsonl").read_text(encoding="utf-8") == before


def test_prepare_refuses_a_report_path_that_aliases_an_output(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    with pytest.raises(ValueError, match="somewhere else"):
        prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5,
                             report_path=tmp_path / "out" / "validation.jsonl")
    with pytest.raises(ValueError, match="somewhere else"):
        prepare_data.prepare(source, tmp_path / "out2", FakeTokenizer(), 5,
                             report_path=tmp_path / "out2" / prepare_data.SAVED_DATASET_DIR / "report.json")


def test_prepare_reports_the_preparation_id_and_split_hashes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 5)])
    write_split(source, "validation", [case("c", 4, country="US")])
    saved = install_fake_datasets(monkeypatch)
    out = tmp_path / "out"

    report = prepare_data.prepare(source, out, FakeTokenizer(), 5, save_to_disk=True)

    expected = {split: hashlib.sha256((out / f"{split}.jsonl").read_bytes()).hexdigest() for split in
                ("train", "validation")}
    assert report["split_sha256"] == expected
    assert report["hf_dataset"] is True
    assert len(report["preparation_id"]) == 64
    assert (out / prepare_data.SAVED_DATASET_DIR / "preparation_id.txt").read_text(
        encoding="utf-8").strip() == report["preparation_id"]
    # Same kept bytes and limits, same id; a different max_length is a different preparation.
    again = prepare_data.prepare(source, tmp_path / "again", FakeTokenizer(), 5, save_to_disk=True)
    assert again["preparation_id"] == report["preparation_id"]
    longer = prepare_data.prepare(source, tmp_path / "longer", FakeTokenizer(), 6)
    assert longer["preparation_id"] != report["preparation_id"]
    assert len(saved) == 2


def test_prepare_reports_the_source_revision_it_measured(tmp_path, monkeypatch):
    """The report names where the rows came from: `local` for a directory, the pinned commit for the Hub download."""
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 3)])
    write_sums(source, ["train.jsonl", "validation.jsonl"])

    local = prepare_data.prepare(source, tmp_path / "local", FakeTokenizer(), 5)
    assert local["source_revision"] == "local"

    # `resolve_source` is the only Hub step: it is stubbed, so the report's revision is what is checked, not the download.
    monkeypatch.setattr(prepare_data, "resolve_source", lambda selector, revision=None: source)
    hub = prepare_data.prepare("hf", tmp_path / "hub", FakeTokenizer(), 5)
    assert hub["source_revision"] == prepare_data.HF_REVISION
    pinned = prepare_data.prepare("hf", tmp_path / "pinned", FakeTokenizer(), 5, revision="0" * 40)
    assert pinned["source_revision"] == "0" * 40
    # A different revision is a different preparation, which the id records.
    assert pinned["preparation_id"] != hub["preparation_id"]


def test_prepare_no_save_removes_a_stale_dataset_dict(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 3)])
    out = tmp_path / "out"
    stale = out / prepare_data.SAVED_DATASET_DIR
    stale.mkdir(parents=True)
    (stale / "state.json").write_text("{}\n", encoding="utf-8")

    report = prepare_data.prepare(source, out, FakeTokenizer(), 5, save_to_disk=False)

    assert not stale.exists()
    assert report["hf_dataset"] is False
    assert report["preparation_id"] and report["split_sha256"]
    written = json.loads((out / "length_report.json").read_text(encoding="utf-8"))
    assert written["hf_dataset"] is False and written["preparation_id"] == report["preparation_id"]


def test_prepare_and_main_never_read_the_sealed_test_split(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 3)])
    (source / "test.jsonl").write_text("sealed test rows must never be parsed\n", encoding="utf-8")
    write_sums(source, ["train.jsonl", "validation.jsonl", "test.jsonl"])

    real_open = builtins.open
    real_path_open = pathlib.Path.open

    def guard(file, *args, **kwargs):
        if pathlib.Path(file).name == "test.jsonl":
            raise AssertionError(f"test.jsonl was opened: {file}")
        return real_open(file, *args, **kwargs)

    def path_guard(self, *args, **kwargs):
        if self.name == "test.jsonl":
            raise AssertionError(f"test.jsonl was opened: {self}")
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard)
    monkeypatch.setattr(pathlib.Path, "open", path_guard)

    report = prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5)
    assert report["kept"] == {"train": 1, "validation": 1}
    argv = ["--source", str(source), "--out", str(tmp_path / "out2"), "--max-length", "5",
            "--no-save-to-disk"]
    assert prepare_data.main(argv, tokenizer=FakeTokenizer()) == 0
    assert "validation: kept 1, dropped 0" in capsys.readouterr().out


def test_main_prints_a_summary(tmp_path, capsys):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 9)])
    write_split(source, "validation", [case("c", 4, country="US")])
    argv = ["--source", str(source), "--out", str(tmp_path / "out"), "--max-length", "5",
            "--no-save-to-disk"]

    assert prepare_data.main(argv, tokenizer=FakeTokenizer()) == 0

    printed = capsys.readouterr().out
    assert "train/BR: n=2" in printed
    assert "validation/US: n=1" in printed
    assert "train: kept 1, dropped 1" in printed


def test_main_saves_the_dataset_dict_unless_no_save_to_disk(tmp_path, monkeypatch):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("b", 3)])
    saved = install_fake_datasets(monkeypatch)
    argv = ["--source", str(source), "--out", str(tmp_path / "out"), "--max-length", "5"]

    assert prepare_data.main(argv, tokenizer=FakeTokenizer()) == 0

    [(path, splits)] = saved
    assert path == tmp_path / "out" / prepare_data.SAVED_DATASET_DIR
    assert sorted(splits) == ["train", "validation"]


def test_help_runs_without_a_tokenizer(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("--help must not load a tokenizer")

    monkeypatch.setattr(prepare_data, "load_tokenizer", fail)
    with pytest.raises(SystemExit) as exit_info:
        prepare_data.main(["--help"])
    assert exit_info.value.code == 0


def test_verify_only_skips_unlisted_sealed_files_and_requires_entries(tmp_path):
    import hashlib
    import prepare_data as pd

    (tmp_path / "train.jsonl").write_text("a\n")
    (tmp_path / "validation.jsonl").write_text("b\n")
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{sha('a' + chr(10))}  train.jsonl\n{sha('b' + chr(10))}  validation.jsonl\n{'0' * 64}  test.jsonl\n")
    assert pd.verify_sha256sums(tmp_path, only=("train.jsonl", "validation.jsonl")) == ["train.jsonl", "validation.jsonl"]
    sums.write_text(f"{sha('a' + chr(10))}  train.jsonl\n")
    import pytest
    with pytest.raises(ValueError, match="validation.jsonl"):
        pd.verify_sha256sums(tmp_path, only=("train.jsonl", "validation.jsonl"))


def test_prepare_hashes_the_arrow_files_halo_reads(tmp_path, monkeypatch):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("c", 4)])
    install_fake_datasets(monkeypatch)
    real_save = prepare_data._save_dataset_dict

    def save_with_files(out_dir):
        real_save(out_dir)
        (out_dir / prepare_data.SAVED_DATASET_DIR / "train").mkdir(parents=True)
        (out_dir / prepare_data.SAVED_DATASET_DIR / "train" / "data-0.arrow").write_bytes(b"arrow")

    monkeypatch.setattr(prepare_data, "_save_dataset_dict", save_with_files)
    report = prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5, save_to_disk=True)
    assert report["hf_dataset_sha256"] == {"train/data-0.arrow": hashlib.sha256(b"arrow").hexdigest()}


def test_a_source_inside_the_replaced_saved_tree_is_never_deleted(tmp_path):
    out = tmp_path / "out"
    source = out / prepare_data.SAVED_DATASET_DIR / "raw"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("c", 4)])
    with pytest.raises(ValueError, match="inside"):
        prepare_data.prepare(source, out, FakeTokenizer(), 5, save_to_disk=False)
    assert (source / "train.jsonl").is_file() and (source / "validation.jsonl").is_file()


def test_a_report_that_hard_links_or_names_an_input_is_refused(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3)])
    write_split(source, "validation", [case("c", 4)])
    (source / "test.jsonl").write_text('{"id": "t"}\n', encoding="utf-8")
    write_sums(source, ["train.jsonl", "validation.jsonl"])
    out = tmp_path / "out"
    link = tmp_path / "report-link.json"
    link.hardlink_to(source / "train.jsonl")
    for target in (source / "test.jsonl", source / "SHA256SUMS", link):
        before = target.read_bytes()
        with pytest.raises(ValueError, match="somewhere else"):
            prepare_data.prepare(source, out, FakeTokenizer(), 5, report_path=target)
        assert target.read_bytes() == before


def test_prepare_refuses_an_output_hard_linked_to_a_differently_named_source(tmp_path):
    import os

    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    out = tmp_path / "out"
    out.mkdir()
    os.link(source / "validation.jsonl", out / "train.jsonl")
    before = (source / "validation.jsonl").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="another directory|somewhere else"):
        prepare_data.prepare(source, out, FakeTokenizer(), 5)
    assert (source / "validation.jsonl").read_text(encoding="utf-8") == before


def test_prepare_refuses_two_outputs_that_are_one_file(tmp_path):
    import os

    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").write_text("", encoding="utf-8")
    os.link(out / "train.jsonl", out / "validation.jsonl")
    with pytest.raises(ValueError, match="same file"):
        prepare_data.prepare(source, out, FakeTokenizer(), 5)


def test_prepare_records_the_longest_kept_row(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 3), case("b", 9)])
    write_split(source, "validation", [case("c", 2)])
    report = prepare_data.prepare(source, tmp_path / "out", FakeTokenizer(), 5)
    assert report["longest_kept"] == 3


def test_prepare_refuses_two_outputs_that_are_one_dangling_symlink_target(tmp_path):
    # Both splits would be written through the same not-yet-existing file, validation overwriting train.
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").symlink_to(out / "missing.jsonl")
    (out / "validation.jsonl").symlink_to(out / "missing.jsonl")
    with pytest.raises(ValueError, match="same file"):
        prepare_data.prepare(source, out, FakeTokenizer(), 5)
    assert not (out / "missing.jsonl").exists()


def test_prepare_refuses_a_dangling_symlink_output_that_would_create_a_protected_source(tmp_path):
    source = tmp_path / "source"
    write_split(source, "train", [case("a", 1)])
    write_split(source, "validation", [case("b", 1)])
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").symlink_to(source / "test.jsonl")  # absent: writing would create the held-out split
    with pytest.raises(ValueError, match="source file|another directory"):
        prepare_data.prepare(source, out, FakeTokenizer(), 5)
    assert not (source / "test.jsonl").exists()


def _validation_rows(n_br, n_us, words=5):
    return [case(f"br-{i}", words, "BR") for i in range(n_br)] + [case(f"us-{i}", words, "US") for i in range(n_us)]


def test_eval_subset_keeps_country_shares_and_is_fixed(tmp_path):
    source = tmp_path / "src"
    write_split(source, "train", [case("t-0", 5)])
    rows = _validation_rows(62, 38)
    write_split(source, "validation", rows)
    first = prepare_data.prepare(source, tmp_path / "a", FakeTokenizer(), 100, eval_cases=10)
    # Same rows in another file order pick the same ids.
    write_split(source, "validation", list(reversed(rows)))
    second = prepare_data.prepare(source, tmp_path / "b", FakeTokenizer(), 100, eval_cases=10)
    assert first["eval_subset"]["by_country"] == {"BR": 6, "US": 4}
    assert first["eval_subset"]["ids"] == second["eval_subset"]["ids"]
    assert first["kept"]["validation"] == 10 and first["eval_subset"]["of_fitting"] == 100
    written = [json.loads(line)["id"] for line in (tmp_path / "a" / "validation.jsonl").read_text().splitlines()]
    assert sorted(written) == first["eval_subset"]["ids"]
    assert first["kept"]["train"] == 1


def test_eval_subset_chooses_only_rows_that_fit_and_changes_the_preparation_id(tmp_path):
    source = tmp_path / "src"
    write_split(source, "train", [case("t-0", 5)])
    rows = _validation_rows(8, 4) + [case("br-long", 500, "BR")]
    write_split(source, "validation", rows)
    subset = prepare_data.prepare(source, tmp_path / "a", FakeTokenizer(), 100, eval_cases=6)
    full = prepare_data.prepare(source, tmp_path / "b", FakeTokenizer(), 100)
    assert "br-long" not in subset["eval_subset"]["ids"]
    assert subset["dropped"]["validation"][0]["id"] == "br-long"
    assert subset["eval_subset"]["by_country"] == {"BR": 4, "US": 2}
    assert "eval_subset" not in full and full["kept"]["validation"] == 12
    assert subset["preparation_id"] != full["preparation_id"]


def test_eval_subset_larger_than_the_split_keeps_every_row(tmp_path):
    source = tmp_path / "src"
    write_split(source, "train", [case("t-0", 5)])
    write_split(source, "validation", _validation_rows(3, 2))
    report = prepare_data.prepare(source, tmp_path / "a", FakeTokenizer(), 100, eval_cases=300)
    assert report["kept"]["validation"] == 5 and report["eval_subset"]["cases"] == 5


def test_eval_subset_refuses_a_negative_size(tmp_path):
    source = tmp_path / "src"
    write_split(source, "train", [case("t-0", 5)])
    write_split(source, "validation", _validation_rows(3, 2))
    with pytest.raises(ValueError, match="eval_cases"):
        prepare_data.prepare(source, tmp_path / "a", FakeTokenizer(), 100, eval_cases=-1)
