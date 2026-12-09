# SPDX-License-Identifier: Apache-2.0
"""Review round 3 (H4, M3, M2, H5): publication into an owned generation tree, one atomic pointer, a verified
rollout manifest and a verified export for production, ``--allow-unverified`` for smoke only."""
import json

import pytest

import build_groups as bg
import collect_rollouts as cr
from conftest import write_jsonl
from test_build_groups_review import one_case, priced


def _inputs(tmp_path, case_id="r3-0"):
    case, rollout = one_case(case_id)
    rp, cp, wp = tmp_path / "rollouts.jsonl", tmp_path / "cases.jsonl", tmp_path / "wc.jsonl"
    write_jsonl(rp, [rollout])
    write_jsonl(cp, [case])
    write_jsonl(wp, [priced(rollout)])
    return rp, cp, wp


def _argv(rp, cp, wp, out, *extra):
    return ["merge", "--rollouts", str(rp), "--cases", str(cp), "--wc-scored", str(wp), "--out-dir", str(out), *extra]


def _export(tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text("{}", encoding="utf-8")
    return export


def _manifest(rp, cp, export, **override):
    body = {"cases_sha256": bg.file_sha256(cp), "revision": "r1", "export_digest": cr.export_digest(export),
            "rollouts_sha256": cr.rollouts_digest(rp)}
    body.update(override)
    rp.with_name(rp.name + ".manifest.json").write_text(json.dumps(body), encoding="utf-8")


def _record(tmp_path, cp, value=None):
    path = tmp_path / "SHA256SUMS"
    path.write_text(f"{'0' * 64}  validation.jsonl\n{value or bg.file_sha256(cp)}  train.jsonl\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ H4: never touch files we did not write


def test_merge_into_a_directory_with_foreign_files_is_refused_and_keeps_them(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "vol-rl"
    (out / "checkpoints").mkdir(parents=True)
    keep = out / "checkpoints" / "weights.bin"
    keep.write_bytes(b"weights")
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    assert bg.main(_argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")) == 2
    assert "did not write" in capsys.readouterr().err
    assert keep.read_bytes() == b"weights" and (out / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_remerge_into_our_own_tree_keeps_every_generation_and_foreign_siblings_untouched(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")
    assert bg.main(argv) == 0
    first, first_id = bg.resolve_generation(out)
    (tmp_path / "sibling.txt").write_text("sibling", encoding="utf-8")
    assert bg.main([*argv, "--group-size", "4"]) == 0
    assert first.is_dir() and (tmp_path / "sibling.txt").exists()
    assert bg.resolve_generation(out)[1] == first_id  # same inputs, same content-addressed generation


# ------------------------------------------------------------------ M3: immutable generations, one pointer


def test_pointer_names_a_complete_generation_and_resolves_once(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "groups"
    assert bg.main(_argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")) == 0
    directory, generation = bg.resolve_generation(out)
    assert directory == out / "generations" / generation
    assert {p.name for p in directory.iterdir()} == {"arm_a.jsonl", "arm_b.jsonl", "report.json"}
    assert json.loads((directory / "report.json").read_text(encoding="utf-8"))["generation"] == generation
    assert (out / "CURRENT").exists()


def test_resolve_refuses_a_generation_changed_after_publication(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "groups"
    assert bg.main(_argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")) == 0
    directory, _ = bg.resolve_generation(out)
    (directory / "arm_b.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        bg.resolve_generation(out)


def test_a_failed_publication_leaves_the_pointer_on_the_previous_generation(tmp_path, monkeypatch):
    rp, cp, wp = _inputs(tmp_path)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")
    assert bg.main(argv) == 0
    before = bg.resolve_generation(out)
    write_jsonl(wp, [])  # nothing priced: a second, different outcome
    case, rollout = one_case("r3-other")
    write_jsonl(rp, [rollout]); write_jsonl(cp, [case]); write_jsonl(wp, [priced(rollout)])
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(bg.os, "replace", boom)
    with pytest.raises(OSError):
        bg.main(argv)
    monkeypatch.undo()
    assert bg.resolve_generation(out) == before
    assert not [p for p in out.iterdir() if p.name.startswith(".") and p.name != bg.MARKER]


# ------------------------------------------------------------------ M2: manifest and release SHA256SUMS


def test_production_merge_requires_the_manifest(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    assert bg.main(argv) == 2 and "manifest" in capsys.readouterr().err and not out.exists()


def test_production_merge_takes_the_expected_digest_from_the_release_sums(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    out = tmp_path / "groups"
    wrong = _record(tmp_path, cp, "0" * 64)
    assert bg.main(_argv(rp, cp, wp, out, "--release-sums", str(wrong), "--export-dir", str(export))) == 2
    assert "release SHA256SUMS" in capsys.readouterr().err and not out.exists()
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    assert bg.main(argv) == 0
    report = json.loads((bg.resolve_generation(out)[0] / "report.json").read_text(encoding="utf-8"))
    assert report["export_digest"] == cr.export_digest(export) and report["revision"] == "r1"


def test_a_bare_cases_sha256_is_not_a_production_pin(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--export-dir", str(export))
    assert bg.main(argv) == 2 and "--release-sums" in capsys.readouterr().err


def test_manifest_without_an_export_digest_or_with_another_export_is_refused(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    _manifest(rp, cp, export, export_digest=None)
    assert bg.main(argv) == 2 and "export" in capsys.readouterr().err
    _manifest(rp, cp, export, export_digest="0" * 64)
    assert bg.main(argv) == 2 and "export" in capsys.readouterr().err and not out.exists()


def test_allow_unverified_still_checks_a_manifest_that_exists(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export, cases_sha256="f" * 64)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified")
    assert bg.main(argv) == 2 and "collected from cases" in capsys.readouterr().err


def test_report_carries_the_export_digest_for_the_train_step(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--cases-sha256", bg.file_sha256(cp), "--allow-unverified", "--export-dir", str(export))
    assert bg.main(argv) == 0
    report = json.loads((bg.resolve_generation(out)[0] / "report.json").read_text(encoding="utf-8"))
    cr.check_export(report["export_digest"], export)


def test_rollouts_collected_with_the_lookup_turn_are_refused(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export, tool_schema_sha256="0" * 64)
    argv = _argv(rp, cp, wp, tmp_path / "groups", "--cases-sha256", bg.file_sha256(cp), "--export-dir", str(export),
                 "--allow-unverified")
    assert bg.main(argv) == 2
    assert "lookup tool turn" in capsys.readouterr().err
