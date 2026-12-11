# SPDX-License-Identifier: Apache-2.0
"""Focused tests for joining rollout shards: the merged manifest, every refusal, and a production merge."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_groups  # noqa: E402
import collect_rollouts  # noqa: E402
from soft_reward import POLICIES  # noqa: E402
import combine_rollouts  # noqa: E402
from task_score import case_prompt  # noqa: E402

PROMPT = """[CONTEXTO REGULATÓRIO]
# Ruleset t@2026-01-01

[redação aplicável à data de revisão | versão: v1]

[r-1] Um fundo deve cobrar taxa justa.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.

Data de revisão: 2026-01-15"""

GOLD = {"overall": "approvable", "findings": []}

# The settings every shard of one run shares.
SETTINGS = {
    "model": "m",
    "revision": "rev-1",
    "seed": 1234,
    "group_size": 2,
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 6144,
    "chat_template_kwargs": {"enable_thinking": False},
}


def prompt_for(case_id):
    """The case prompt, with the case ID in it so two cases never share a prompt."""
    return f"{PROMPT}\n\n[c-9] Cláusula do caso {case_id}."


def make_case(case_id, split="train"):
    return {
        "id": case_id,
        "split": split,
        "messages": [
            {"role": "user", "content": prompt_for(case_id)},
            {"role": "assistant", "content": json.dumps(GOLD)},
        ],
    }


def rollout(case_id, finals=("a", "b")):
    return {
        "case_id": case_id,
        "stratum": "clean",
        "prompt": [{"role": "user", "content": prompt_for(case_id)}],
        "completions": list(finals),
        "finish_reasons": ["stop"] * len(finals),
        "model": "m",
        "chat_template_kwargs": {"enable_thinking": False},
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def shard(tmp_path, name, cases, **overrides):
    """A collected shard with the collector's manifest beside it, as one job wrote it."""
    path = tmp_path / name
    rows = overrides.pop("rows", [rollout(case["id"]) for case in cases])
    write_jsonl(path, rows)
    case_file = tmp_path / f"{name}.cases.jsonl"
    write_jsonl(case_file, cases)
    manifest = {
        "case_ids": [case["id"] for case in cases],
        "prompt_sha256": {case["id"]: collect_rollouts._sha256(case_prompt(case)) for case in cases},
        **SETTINGS,
        "export_digest": None,
        "cases_sha256": collect_rollouts.file_sha256(case_file),
        "n_cases": len(cases),
        "rollouts_sha256": collect_rollouts.rollouts_digest(path),
        "rollouts_rows": len(rows),
    }
    manifest.update(overrides)
    Path(f"{path}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def train_cases(tmp_path, cases):
    path = tmp_path / "train.jsonl"
    write_jsonl(path, cases)
    return path


def export_dir(tmp_path, name="export"):
    """A served export: a config and one weight shard, so its digest is not the empty one."""
    directory = tmp_path / name
    (directory / "sub").mkdir(parents=True)
    (directory / "config.json").write_text("{}\n", encoding="utf-8")
    (directory / "sub" / "model.safetensors").write_bytes(b"weights")
    return directory


def manifest_of(out):
    return json.loads(Path(f"{out}.manifest.json").read_text(encoding="utf-8"))


def test_combine_joins_rows_in_shard_order_and_records_the_manifest(tmp_path):
    first, second = [make_case("a-1"), make_case("a-2")], [make_case("b-1")]
    s1 = shard(tmp_path, "shard-1.jsonl", first)
    s2 = shard(tmp_path, "shard-2.jsonl", second, rows=[rollout("b-1", ("x", "y"))])
    cases_path = train_cases(tmp_path, first + second)
    out = tmp_path / "merged" / "rollouts.jsonl"

    manifest = combine_rollouts.combine([s1, s2], cases_path, out)

    assert out.read_bytes() == s1.read_bytes() + s2.read_bytes()
    rows = collect_rollouts.read_jsonl(out)
    assert [row["case_id"] for row in rows] == ["a-1", "a-2", "b-1"]
    assert manifest == manifest_of(out)
    assert manifest["revision"] == "rev-1" and manifest["model"] == "m"
    assert (manifest["seed"], manifest["group_size"], manifest["max_tokens"]) == (1234, 2, 6144)
    assert (manifest["temperature"], manifest["top_p"]) == (1.0, 1.0)
    assert manifest["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["case_ids"] == ["a-1", "a-2", "b-1"] and manifest["n_cases"] == 3
    assert manifest["prompt_sha256"] == {case["id"]: collect_rollouts._sha256(case_prompt(case))
                                         for case in first + second}
    assert manifest["cases_sha256"] == collect_rollouts.file_sha256(cases_path)
    assert manifest["rollouts_sha256"] == collect_rollouts.rollouts_digest(out)
    assert manifest["rollouts_rows"] == 3
    assert manifest["combined_from"] == [
        {"path": "shard-1.jsonl", "rollouts_sha256": collect_rollouts.rollouts_digest(s1)},
        {"path": "shard-2.jsonl", "rollouts_sha256": collect_rollouts.rollouts_digest(s2)},
    ]
    assert manifest["export_digest"] is None and "export_digest_attested" not in manifest
    # Nothing but the two files the combine wrote is left behind.
    assert sorted(path.name for path in out.parent.iterdir()) == ["rollouts.jsonl", "rollouts.jsonl.manifest.json"]


def test_case_ids_digest_is_the_collectors_and_a_prefix_of_it_round_trips(tmp_path):
    cases = [make_case("b"), make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    out = tmp_path / "rollouts.jsonl"
    manifest = combine_rollouts.combine([s], train_cases(tmp_path, cases), out)
    ids_file = tmp_path / "ids.txt"
    ids_file.write_bytes(b"b\na\n")
    _, digest = collect_rollouts.select_frozen_cases(cases, ids_file, 2)
    assert manifest["case_ids"] == ["b", "a"]
    assert manifest["case_ids_sha256"] == digest == combine_rollouts.case_ids_digest(["b", "a"])


def test_an_export_dir_attests_a_digest_no_shard_recorded(tmp_path):
    cases = [make_case("a")]
    directory = export_dir(tmp_path)
    out = tmp_path / "rollouts.jsonl"
    manifest = combine_rollouts.combine([shard(tmp_path, "shard.jsonl", cases)], train_cases(tmp_path, cases), out,
                                        directory)
    assert manifest["export_digest"] == collect_rollouts.export_digest(directory)
    assert manifest["export_digest_attested"] is True


def test_a_digest_the_shards_record_is_kept_and_checked_against_the_export(tmp_path):
    cases = [make_case("a")]
    served = export_dir(tmp_path)
    s = shard(tmp_path, "shard.jsonl", cases, export_digest=collect_rollouts.export_digest(served))
    out = tmp_path / "rollouts.jsonl"
    manifest = combine_rollouts.combine([s], train_cases(tmp_path, cases), out, served)
    assert manifest["export_digest"] == collect_rollouts.export_digest(served)
    assert "export_digest_attested" not in manifest

    other = export_dir(tmp_path, name="other")
    (other / "config.json").write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(combine_rollouts.CombineRefused, match="export"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "again.jsonl", other)
    assert not (tmp_path / "again.jsonl").exists()


def test_a_shard_without_a_manifest_is_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    Path(f"{s}.manifest.json").unlink()
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match="manifest"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), out)
    assert not out.exists() and not Path(f"{out}.manifest.json").exists()


def test_empty_manifest_case_ids_are_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases, case_ids=[])
    with pytest.raises(combine_rollouts.CombineRefused, match="case_ids"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "out.jsonl")


def test_combine_publishes_the_single_read_shard_bytes_verbatim(tmp_path, monkeypatch):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    original = s.read_bytes().rstrip(b"\n")
    s.write_bytes(original)
    manifest = json.loads(Path(f"{s}.manifest.json").read_text(encoding="utf-8"))
    manifest["rollouts_sha256"] = collect_rollouts.rollouts_digest(s)
    Path(f"{s}.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    read_bytes = Path.read_bytes
    reads = 0

    def count_shard_reads(path):
        nonlocal reads
        if path == s:
            reads += 1
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", count_shard_reads)
    out = tmp_path / "published.jsonl"
    combine_rollouts.combine([s], train_cases(tmp_path, cases), out)

    assert reads == 1
    assert out.read_bytes() == original


def test_edited_rows_are_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    rows = collect_rollouts.read_jsonl(s)
    rows[0]["completions"] = ["edited", "b"]
    write_jsonl(s, rows)
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match="rollouts_sha256"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), out)
    assert not out.exists()


@pytest.mark.parametrize("key,value", [
    ("revision", "rev-2"),
    ("model", "other"),
    ("seed", 7),
    ("group_size", 4),
    ("temperature", 0.7),
    ("top_p", 0.9),
    ("max_tokens", 99),
    ("chat_template_kwargs", {"enable_thinking": True}),
    ("export_digest", "0" * 64),
])
def test_shards_that_disagree_on_a_shared_setting_are_refused(tmp_path, key, value):
    cases = [make_case("a"), make_case("b")]
    good = shard(tmp_path, "good.jsonl", [cases[0]])
    odd = shard(tmp_path, "odd.jsonl", [cases[1]], **{key: value})
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match=key):
        combine_rollouts.combine([good, odd], train_cases(tmp_path, cases), out)
    assert not out.exists() and not Path(f"{out}.manifest.json").exists()


def test_a_shard_collected_with_a_tool_schema_is_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases, tool_schema_sha256="1" * 64)
    with pytest.raises(combine_rollouts.CombineRefused, match="tool_schema_sha256"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "rollouts.jsonl")


def test_a_case_id_in_two_shards_is_refused(tmp_path):
    cases = [make_case("a"), make_case("b")]
    first = shard(tmp_path, "first.jsonl", [cases[0], cases[1]])
    second = shard(tmp_path, "second.jsonl", [cases[1]])
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match="two shards"):
        combine_rollouts.combine([first, second], train_cases(tmp_path, cases), out)
    assert not out.exists()


def test_rows_in_a_different_order_than_the_manifest_are_accepted(tmp_path):
    """A collector resume appends a retried case after the earlier rows, so file order is not the manifest's order."""
    cases = [make_case("a"), make_case("b")]
    s = shard(tmp_path, "shard.jsonl", cases, rows=[rollout("b"), rollout("a")])
    out = tmp_path / "rollouts.jsonl"

    manifest = combine_rollouts.combine([s], train_cases(tmp_path, cases), out)

    assert [row["case_id"] for row in collect_rollouts.read_jsonl(out)] == ["b", "a"]
    assert manifest["case_ids"] == ["a", "b"]
    assert manifest["n_cases"] == 2 and manifest["rollouts_rows"] == 2


def test_a_repeated_row_or_a_row_outside_the_manifest_is_refused(tmp_path):
    cases = [make_case("a"), make_case("b")]
    repeated = shard(tmp_path, "repeated.jsonl", cases, rows=[rollout("a"), rollout("b"), rollout("a")])
    unknown = shard(tmp_path, "unknown.jsonl", cases, rows=[rollout("a"), rollout("c")])
    cases_path = train_cases(tmp_path, cases)
    for s, match in ((repeated, "more than once"), (unknown, "case_ids")):
        out = tmp_path / f"{s.stem}.merged.jsonl"
        with pytest.raises(combine_rollouts.CombineRefused, match=match):
            combine_rollouts.combine([s], cases_path, out)
        assert not out.exists()


def case_file(tmp_path, name):
    return tmp_path / f"{name}.cases.jsonl"


def test_a_shard_case_file_is_verified_against_the_shard_and_the_cases(tmp_path):
    cases = [make_case("a"), make_case("b")]
    s = shard(tmp_path, "shard.jsonl", cases)
    cases_path = train_cases(tmp_path, cases)
    out = tmp_path / "rollouts.jsonl"

    manifest = combine_rollouts.combine([s], cases_path, out, shard_cases=[case_file(tmp_path, "shard.jsonl")])

    assert manifest["shard_cases_verified"] is True and manifest_of(out)["shard_cases_verified"] is True
    assert manifest["cases_sha256"] == collect_rollouts.file_sha256(cases_path)


def test_without_shard_case_files_the_manifest_says_so(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    manifest = combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "rollouts.jsonl")
    assert manifest["shard_cases_verified"] is False


def test_a_shard_case_file_edited_after_collection_is_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    file = case_file(tmp_path, "shard.jsonl")
    with file.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match="cases_sha256"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), out,
                                 shard_cases=[file])
    assert not out.exists()


def test_a_shard_case_file_line_that_is_not_the_cases_line_is_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    changed = make_case("a")
    changed["messages"][0]["content"] = prompt_for("a") + "\n[c-8] Mudou."
    with pytest.raises(combine_rollouts.CombineRefused, match="same line"):
        combine_rollouts.combine([s], train_cases(tmp_path, [changed]), tmp_path / "rollouts.jsonl",
                                 shard_cases=[case_file(tmp_path, "shard.jsonl")])


def test_a_shard_case_file_without_the_manifests_cases_is_refused(tmp_path):
    cases = [make_case("a"), make_case("b")]
    s = shard(tmp_path, "shard.jsonl", cases)
    file = case_file(tmp_path, "shard.jsonl")
    write_jsonl(file, cases[:1])
    manifest_path = Path(f"{s}.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cases_sha256"] = collect_rollouts.file_sha256(file)
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(combine_rollouts.CombineRefused, match="holds no case"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "rollouts.jsonl",
                                 shard_cases=[file])


def test_the_shard_case_files_must_answer_the_shards_one_for_one(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    with pytest.raises(combine_rollouts.CombineRefused, match="one per shard"):
        combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "rollouts.jsonl",
                                 shard_cases=[case_file(tmp_path, "shard.jsonl"), case_file(tmp_path, "shard.jsonl")])


def test_the_cli_passes_the_shard_case_files_through(tmp_path, capsys):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    out = tmp_path / "rollouts.jsonl"
    code = combine_rollouts.main(["--shards", str(s), "--shard-cases", str(case_file(tmp_path, "shard.jsonl")),
                                  "--cases", str(train_cases(tmp_path, cases)), "--out", str(out)])
    assert code == 0, capsys.readouterr().err
    assert manifest_of(out)["shard_cases_verified"] is True


def test_a_case_missing_from_cases_or_outside_train_is_refused(tmp_path):
    missing = make_case("missing")
    outside = make_case("held-out", split="validation")
    for case, cases, match in ((missing, [outside], "not in --cases"), (outside, [outside], "train split")):
        s = shard(tmp_path, f"{case['id']}.jsonl", [case])
        with pytest.raises(combine_rollouts.CombineRefused, match=match):
            combine_rollouts.combine([s], train_cases(tmp_path, cases), tmp_path / "rollouts.jsonl")


def test_a_prompt_that_does_not_match_the_shard_manifest_is_refused(tmp_path):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    changed = make_case("a")
    changed["messages"][0]["content"] = prompt_for("a") + "\n[c-8] Mudou."
    out = tmp_path / "rollouts.jsonl"
    with pytest.raises(combine_rollouts.CombineRefused, match="prompt"):
        combine_rollouts.combine([s], train_cases(tmp_path, [changed]), out)
    assert not out.exists()


def test_cli_writes_both_files_and_exits_zero(tmp_path, capsys):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    out = tmp_path / "rollouts.jsonl"
    assert combine_rollouts.main(["--shards", str(s), "--cases", str(train_cases(tmp_path, cases)),
                                  "--out", str(out)]) == 0
    assert out.exists() and Path(f"{out}.manifest.json").exists()
    assert capsys.readouterr().out.strip().startswith("{")


def test_cli_refusal_exits_two_and_writes_nothing(tmp_path, capsys):
    cases = [make_case("a")]
    s = shard(tmp_path, "shard.jsonl", cases)
    Path(f"{s}.manifest.json").unlink()
    out = tmp_path / "rollouts.jsonl"
    assert combine_rollouts.main(["--shards", str(s), "--cases", str(train_cases(tmp_path, cases)),
                                  "--out", str(out)]) == 2
    assert "manifest" in capsys.readouterr().err
    assert not out.exists() and not Path(f"{out}.manifest.json").exists()


def test_the_output_passes_a_production_merge_check(tmp_path):
    """The merged file and manifest are what `build_groups.py merge` verifies before it prices a generation."""
    cases = [make_case("a-1"), make_case("a-2"), make_case("b-1")]
    s1 = shard(tmp_path, "shard-1.jsonl", cases[:2])
    s2 = shard(tmp_path, "shard-2.jsonl", cases[2:])
    cases_path = train_cases(tmp_path, cases)
    served = export_dir(tmp_path)
    out = tmp_path / "rollouts.jsonl"
    combine_rollouts.combine([s1, s2], cases_path, out, served)

    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{collect_rollouts.file_sha256(cases_path)}  train.jsonl\n", encoding="utf-8")
    args = SimpleNamespace(release_sums=str(sums), cases_sha256=None, allow_unverified=False,
                           cases=str(cases_path), rollouts=str(out), export_dir=str(served))
    actual, manifest, refusal = build_groups._verify_inputs(args)

    assert refusal is None
    assert actual == collect_rollouts.file_sha256(cases_path)
    assert manifest["rollouts_sha256"] == collect_rollouts.rollouts_digest(out)
    assert manifest["export_digest"] == collect_rollouts.export_digest(served)


def test_a_production_merge_accepts_the_output(tmp_path, capsys):
    cases = [make_case("a"), make_case("b")]
    s = shard(tmp_path, "shard.jsonl", cases)
    cases_path = train_cases(tmp_path, cases)
    served = export_dir(tmp_path)
    out = tmp_path / "rollouts.jsonl"
    combine_rollouts.combine([s], cases_path, out, served)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{collect_rollouts.file_sha256(cases_path)}  train.jsonl\n", encoding="utf-8")
    wc = tmp_path / "wc.jsonl"
    write_jsonl(wc, [
        {"case_id": row["case_id"], "prompt": row["prompt"],
         "completions": [[{"role": "assistant", "content": final}] for final in row["completions"]],
         "flags": [{policy: False for policy in POLICIES}] * 2}
        for row in collect_rollouts.read_jsonl(out)
    ])
    groups = tmp_path / "groups"

    code = build_groups.main([
        "merge", "--rollouts", str(out), "--cases", str(cases_path), "--wc-scored", str(wc),
        "--out-dir", str(groups), "--group-size", "2", "--release-sums", str(sums), "--export-dir", str(served),
    ])

    assert code == 0, capsys.readouterr().err
    generation, _ = build_groups.resolve_generation(groups)
    report = json.loads((generation / "report.json").read_text(encoding="utf-8"))
    assert report["kept"] == 2 and report["verified"] is True
    assert report["revision"] == "rev-1"
    assert report["export_digest"] == collect_rollouts.export_digest(served)


def test_a_shard_without_a_final_line_break_keeps_its_bytes(tmp_path):
    cases = [make_case("a")]
    first = shard(tmp_path, "first.jsonl", [cases[0]])
    first.write_bytes(first.read_bytes().rstrip(b"\n"))
    manifest = json.loads(Path(f"{first}.manifest.json").read_text(encoding="utf-8"))
    manifest["rollouts_sha256"] = collect_rollouts.rollouts_digest(first)
    Path(f"{first}.manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    out = tmp_path / "rollouts.jsonl"

    combine_rollouts.combine([first], train_cases(tmp_path, cases), out)

    assert out.read_bytes() == first.read_bytes()
    assert [row["case_id"] for row in collect_rollouts.read_jsonl(out)] == ["a"]
    assert manifest_of(out)["rollouts_rows"] == 1
