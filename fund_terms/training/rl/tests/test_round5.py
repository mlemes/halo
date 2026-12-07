# SPDX-License-Identifier: Apache-2.0
"""Astra round 5, RL: generation.json beside Halo's output dir (#1), edit facts compared on the enclosing source clause
(#2, #3), linking auxiliaries before negation (#4), business vs calendar days (#5), an evidence window bounded by
paragraph or table cell (#6), a restated percent keeps its unit (#7), a resume verifies the rollouts it appends to
(#8), the tool schema checked at merge (#9)."""
import json
import sys
from decimal import Decimal

import pytest

import build_groups as bg
import collect_rollouts as cr
import task_score as ts
import train_attempt as ta
from conftest import RL_DIR, write_jsonl
from test_build_groups_round3 import _argv, _export, _inputs, _manifest, _record
from test_collect_rollouts import small_cases

HALO_ROOT = RL_DIR.parents[2]


# ------------------------------------------------------------------ #1 Halo's output-dir guard


def _halo_guard():
    """Halo's own ``_validate_output_dir`` when this checkout can import it, else its condition reproduced."""
    if str(HALO_ROOT) not in sys.path:
        sys.path.insert(0, str(HALO_ROOT))
    try:
        from halo.entrypoints.run_setup import _validate_output_dir
    except Exception:  # noqa: BLE001 - torch or another heavy import missing: fall back to the same rule
        import os

        def _validate_output_dir(output_dir):
            if os.path.exists(output_dir) and [
                item for item in os.listdir(output_dir) if item not in ("run_logs", "run_plan.json")
                and not item.startswith((".fs_probe", "reference_cache"))
            ]:
                raise ValueError(f"Output directory '{output_dir}' already exists and is not empty.")

    return _validate_output_dir


def test_halo_accepts_the_output_dir_the_train_step_prepares(tmp_path):
    attempt = ta.new_attempt_dir(tmp_path / "runs" / "grpo-arm-a")
    ta.write_generation(attempt, generation="g1", groups="/g", export_digest="d")
    output_dir = ta.output_dir(attempt)
    _halo_guard()(str(output_dir))  # Halo aborts a non-empty output_dir; this must not raise
    assert not output_dir.exists() or not any(output_dir.iterdir())
    assert (attempt / "generation.json").is_file() and output_dir.parent == attempt


def test_halo_guard_would_refuse_generation_json_inside_the_output_dir(tmp_path):
    """The guard itself is exercised: the round-4 layout (generation.json in output_dir) is refused by it."""
    attempt = ta.new_attempt_dir(tmp_path)
    (attempt / "generation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        _halo_guard()(str(attempt))


def test_train_gives_halo_the_nested_output_dir_not_the_attempt_dir():
    import inspect

    modal_app = pytest.importorskip("modal_app")
    body = inspect.getsource(modal_app.train._raw_f_)
    assert 'spec["output_dir"] = output_dir = str(attempt)' not in body
    assert "train_attempt.output_dir(attempt)" in body


def test_the_checkpoint_is_bound_by_its_path_inside_the_attempt(tmp_path):
    attempt = ta.new_attempt_dir(tmp_path)
    ta.write_generation(attempt, generation="g", groups="/g", export_digest="d")
    checkpoint = ta.output_dir(attempt) / "checkpoint-5"
    checkpoint.mkdir(parents=True)
    ta.bind_checkpoint(attempt, checkpoint)
    assert json.loads((attempt / "generation.json").read_text(encoding="utf-8"))["checkpoint"] == "out/checkpoint-5"


# ------------------------------------------------------------------ helpers for the score tests

EN = (
    "[REGULATORY CONTEXT]\n[r-1] The fee cap is a maximum of forty percent.\n\n[DOCUMENT]\n"
    "[c-1] Fees: the manager charges a fee of up to 50% a year of the net assets, as the filing states.\n\n"
    "[c-2] Redemption: the manager pays redemption proceeds within 10 days of the request, as the filing states.\n\n"
    "Review date: 2024-05-01"
)
LINE1 = "Fees: the manager charges a fee of up to 50% a year of the net assets, as the filing states."
LINE2 = "Redemption: the manager pays redemption proceeds within 10 days of the request, as the filing states."


def finding(current, replacement, evidence=(LINE1,), clause="c-1"):
    return {"type": "conflict", "clause_id": clause, "document_evidence_ids": list(evidence), "provision_ids": ["r-1"],
            "explanation": "x", "edit": {"current_span": current, "replacement_span": replacement}, "question": None}


def run(pred, gold, prompt=EN):
    raw = "```json\n" + json.dumps({"overall": "not_approvable", "findings": [pred]}, ensure_ascii=False) + "\n```"
    return ts.task_score(raw, {"overall": "not_approvable", "findings": [gold]}, prompt)


# ------------------------------------------------------------------ #2 facts on the enclosing clause


def test_minimal_edit_with_the_percent_outside_the_span_equals_the_gold():
    gold = finding("50%", "40%")
    assert run(gold, gold) == 1.0
    assert run(finding("50", "40"), gold) == 1.0  # the percent sign stays in the clause
    assert run(finding("50", "45"), gold) == 0.0
    assert run(finding("up to 50%", "up to 40%"), gold) == 1.0


def test_a_wider_span_that_changes_a_retained_fact_still_fails():
    gold = finding("50%", "40%")
    assert run(finding("up to 50% a year", "up to 40% a year and 5 days"), gold) == 0.0
    assert run(finding("up to 50% a year", "up to 40% a year"), gold) == 1.0


# ------------------------------------------------------------------ #3 a bare gold value keeps the clause comparator


def test_bare_gold_value_does_not_admit_another_comparator():
    gold = finding("50%", "40%")  # the clause says "up to": the result is "up to 40%"
    assert run(finding("up to 50%", "more than 40%"), gold) == 0.0
    assert run(finding("up to 50%", "at least 40%"), gold) == 0.0
    assert run(finding("up to 50%", "up to 40%"), gold) == 1.0
    assert run(finding("up to 50%", "no more than 40%"), gold) == 1.0


def test_a_gold_clause_without_a_comparator_keeps_the_bare_exception():
    prompt = EN.replace("up to 50%", "50%")
    gold = finding("50%", "40%", evidence=(LINE1.replace("up to 50%", "50%"),))
    pred = finding("50%", "no more than 40%", evidence=(LINE1.replace("up to 50%", "50%"),))
    assert run(pred, gold, prompt) == 1.0


# ------------------------------------------------------------------ #4 linking auxiliaries before negation

PT = (
    "[CONTEXTO REGULATÓRIO]\n[r-1] Vedada a aquisição de ativos de partes relacionadas.\n\n[DOCUMENTO]\n"
    "[c-1] Partes relacionadas: o Fundo pode adquirir ativos de partes relacionadas ao gestor, conforme o regulamento.\n"
)
PT_LINE = "Partes relacionadas: o Fundo pode adquirir ativos de partes relacionadas ao gestor, conforme o regulamento."


@pytest.mark.parametrize("aux", ["sejam", "são", "forem", "estejam", "seja", "for", "é", "esteja"])
def test_portuguese_linking_verbs_do_not_take_the_negation(aux):
    base = ts._facts("partes que não relacionadas", "pt")
    assert ts._facts(f"partes que não {aux} relacionadas", "pt") == base


def test_english_linking_verbs_do_not_take_the_negation():
    base = ts._facts("parties that are not related", "en")
    assert ts._facts("parties that are not being related", "en") == base
    assert ts._facts("parties that are not been related", "en") == base


def test_negation_with_a_linking_verb_scores_like_the_gold():
    gold = finding("partes relacionadas ao gestor", "partes que não são relacionadas ao gestor", evidence=(PT_LINE,))
    pred = finding("partes relacionadas ao gestor", "partes que não sejam relacionadas ao gestor", evidence=(PT_LINE,))
    assert run(pred, gold, PT) == 1.0
    other = finding("partes relacionadas ao gestor", "partes que não sejam coligadas ao gestor", evidence=(PT_LINE,))
    assert run(other, gold, PT) == 0.0


# ------------------------------------------------------------------ #5 business vs calendar days


def test_business_and_calendar_days_are_different_units():
    gold = finding("10 days", "5 business days", evidence=(LINE2,), clause="c-2")
    assert run(finding("10 days", "5 business days", evidence=(LINE2,), clause="c-2"), gold) == 1.0
    assert run(finding("10 days", "five working days", evidence=(LINE2,), clause="c-2"), gold) == 1.0
    assert run(finding("10 days", "5 calendar days", evidence=(LINE2,), clause="c-2"), gold) == 0.0
    assert ts._facts("em 5 dias úteis", "pt") != ts._facts("em 5 dias corridos", "pt")
    assert ts._facts("em cinco dias úteis", "pt") == ts._facts("em 5 dias úteis", "pt")


# ------------------------------------------------------------------ #6 evidence window per paragraph / cell

CTX = "[REGULATORY CONTEXT]\n[r-1] The fee cap is a maximum of forty percent.\n\n"
CELLS = CTX + (
    "[DOCUMENT]\n<table><tr><td>Fees: the manager charges a fee of up to 50% a year of the net assets of the fund.</td></tr>"
    "<tr><td>Redemption: the manager pays redemption proceeds within 10 days of the request of the holder.</td></tr></table>\n"
)
CELL1 = "Fees: the manager charges a fee of up to 50% a year of the net assets of the fund."
CELL2 = "Redemption: the manager pays redemption proceeds within 10 days of the request of the holder."


def test_evidence_in_another_table_cell_is_not_at_the_locus():
    gold = finding("50%", "40%", evidence=("fees-slug",))
    assert run(finding("50%", "40%", evidence=(CELL1,)), gold, CELLS) == 1.0
    assert run(finding("50%", "40%", evidence=(CELL2,)), gold, CELLS) == 0.0


def test_evidence_in_another_paragraph_is_not_at_the_locus():
    prompt = CTX + (
        "[DOCUMENT]\nFees: the manager charges a fee of up to 50% a year of the net assets of the fund\n\n"
        "Redemption: the manager pays redemption proceeds within 10 days of the request of the holder\n"
    )
    gold = finding("50%", "40%", evidence=("fees-slug",))
    same = "Fees: the manager charges a fee of up to 50% a year of the net assets of the fund"
    other = "Redemption: the manager pays redemption proceeds within 10 days of the request of the holder"
    assert run(finding("50%", "40%", evidence=(same,)), gold, prompt) == 1.0
    assert run(finding("50%", "40%", evidence=(other,)), gold, prompt) == 0.0


# ------------------------------------------------------------------ #7 a restated percent keeps its unit


def test_restated_percent_keeps_the_percent_unit():
    facts = ts._facts("o limite é de 40 (quarenta por cento) do patrimônio", "pt")
    assert ("q", "eq", Decimal(40), "percent") in facts
    assert facts == ts._facts("o limite é de 40% do patrimônio", "pt")
    assert ts._facts("40% (quarenta por cento)", "pt") == ts._facts("40%", "pt")


# ------------------------------------------------------------------ #8 resume verifies the existing rows


def test_resume_refuses_rollouts_that_no_longer_match_their_recorded_digest(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", seed=0, group_size=2)
    cr.run(cp, out, n_cases=3, **kw)
    manifest_path = out.with_name(out.name + ".manifest.json")
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["rollouts_sha256"]
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    rows[0]["completions"][0] += " tampered"
    write_jsonl(out, rows)
    with pytest.raises(cr.ManifestMismatch, match="rollouts"):
        cr.run(cp, out, n_cases=3, **kw)
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["rollouts_sha256"] == recorded  # not rewritten


def test_resume_of_an_untouched_file_still_works_and_keeps_the_digest(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", seed=0, group_size=2)
    cr.run(cp, out, n_cases=3, **kw)
    cr.run(cp, out, n_cases=3, **kw)
    manifest = json.loads(out.with_name(out.name + ".manifest.json").read_text(encoding="utf-8"))
    assert manifest["rollouts_sha256"] == cr.rollouts_digest(out)


def test_an_interrupted_run_leaves_no_digest_so_a_resume_is_not_refused(tmp_path, mock_server):
    cp, out = small_cases(tmp_path), tmp_path / "r.jsonl"
    kw = dict(base_url=mock_server.base_url, model="m", revision="r1", seed=0, group_size=2)
    cr.run(cp, out, n_cases=3, **kw)
    manifest_path = out.with_name(out.name + ".manifest.json")
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_text(lines[0] + "\n", encoding="utf-8")
    # what a process killed mid-run leaves: the digest is only recorded once a run ends
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stale = {k: v for k, v in manifest.items() if k not in cr.MUTABLE_MANIFEST_KEYS}
    manifest_path.write_text(json.dumps(stale), encoding="utf-8")
    assert cr.run(cp, out, n_cases=3, **kw)["done_before"] == 1


# ------------------------------------------------------------------ #9 tool schema at merge


def test_production_merge_refuses_a_different_tool_schema(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export, tool_schema_sha256="0" * 64)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    assert bg.main(argv) == 2 and "tool schema" in capsys.readouterr().err and not out.exists()


def test_production_merge_requires_the_tool_schema_digest(tmp_path, capsys):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export, tool_schema_sha256=None)
    out = tmp_path / "groups"
    argv = _argv(rp, cp, wp, out, "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    assert bg.main(argv) == 2 and "tool schema" in capsys.readouterr().err


def test_production_merge_with_the_current_tool_schema_passes(tmp_path):
    rp, cp, wp = _inputs(tmp_path)
    export = _export(tmp_path)
    _manifest(rp, cp, export)
    argv = _argv(rp, cp, wp, tmp_path / "groups", "--release-sums", str(_record(tmp_path, cp)), "--export-dir", str(export))
    assert bg.main(argv) == 0
