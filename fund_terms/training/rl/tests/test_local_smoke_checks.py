# SPDX-License-Identifier: Apache-2.0
"""Review round 3 (M8, M9, M10): the smoke's assertions import and hold on a CPU; the GRPO check needs the tiny
model's tokenizer (built by the smoke run) and skips without it."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

SMOKE = Path(__file__).resolve().parents[2] / "local_smoke" / "checks.py"
FIXTURES = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "cases.jsonl"


@pytest.fixture(scope="module")
def checks():
    spec = importlib.util.spec_from_file_location("smoke_checks", SMOKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_near_miss_prices_a_worsening_edit_at_exactly_zero(checks, tmp_path, monkeypatch):
    from conftest import make_case

    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(make_case("nm-0", "conflict")) + "\n", encoding="utf-8")
    monkeypatch.setenv("WORK", str(tmp_path))
    checks.near_miss(str(path))
    asserted = json.loads((tmp_path / "asserted.json").read_text(encoding="utf-8").splitlines()[-1])
    assert asserted["worsening_edit"] == 0.0 and 0.0 < asserted["near_miss"] < 1.0


@pytest.mark.skipif(not FIXTURES.is_file(), reason="eval fixtures are not in git (see eval/fixtures/make_fixtures.py)")
def test_near_miss_refuses_a_file_without_a_single_conflict_case(checks, tmp_path):
    import task_score

    cases = [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines()]
    multi = [c for c in cases if len(task_score.case_gold(c)["findings"]) > 1][:1]
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(multi[0]) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="no single-finding conflict case"):
        checks.near_miss(str(path))


def smoke_work(env=os.environ) -> Path:
    """The smoke work dir: ``FT_SMOKE_WORK``, else ``WORK`` (what run_local_smoke.sh exports), else the default."""
    return Path(env.get("FT_SMOKE_WORK") or env.get("WORK") or "/mnt/hdd1/halo-local/work")


def test_smoke_work_falls_back_to_work_when_ft_smoke_work_is_unset():
    assert smoke_work({"WORK": "/w"}) == Path("/w")
    assert smoke_work({"FT_SMOKE_WORK": "/f", "WORK": "/w"}) == Path("/f")
    assert smoke_work({"FT_SMOKE_WORK": "", "WORK": "/w"}) == Path("/w")
    assert smoke_work({}) == Path("/mnt/hdd1/halo-local/work")


WORK = smoke_work()


def smoke_layout(work: Path):
    """``(tiny, arms)`` of a smoke work dir as run_local_smoke.sh lays it out: the tokenizer in ``$WORK/tiny`` itself and
    the merge's groups root ``$WORK/arms`` with a ``CURRENT`` pointer (never arm files at its top level). ``None`` when
    this dir does not have that layout (not run yet, or run by an older launcher)."""
    tiny, arms = Path(work) / "tiny", Path(work) / "arms"
    if (tiny / "tokenizer.json").exists() and (arms / "CURRENT").exists():
        return tiny, arms
    return None


def test_smoke_layout_is_the_launchers_not_a_nested_or_flat_one(tmp_path):
    assert smoke_layout(tmp_path) is None
    (tmp_path / "tiny" / "nemotron-h-tiny").mkdir(parents=True)
    (tmp_path / "tiny" / "nemotron-h-tiny" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "arms").mkdir()
    (tmp_path / "arms" / "arm_a.jsonl").write_text("", encoding="utf-8")  # the pre-round-3 flat layout
    assert smoke_layout(tmp_path) is None
    (tmp_path / "tiny" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "arms" / "CURRENT").write_text("{}", encoding="utf-8")
    assert smoke_layout(tmp_path) == (tmp_path / "tiny", tmp_path / "arms")


@pytest.mark.skipif(smoke_layout(WORK) is None, reason="no smoke work dir in the launcher's layout (run run_local_smoke.sh)")
def test_grpo_labels_reads_completions_through_halos_collator_mask(checks, tmp_path, monkeypatch):
    import build_groups

    tiny, arms = smoke_layout(WORK)
    assert build_groups.resolve_generation(arms)[0].parent == arms / "generations"  # resolved with the production helper
    monkeypatch.setenv("WORK", str(tmp_path))
    checks.grpo_labels(str(tiny), str(arms))
    fact = json.loads((tmp_path / "asserted.json").read_text(encoding="utf-8").splitlines()[-1])
    assert fact["padding_positions_masked"] > 0 and fact["padded_width"] == max(fact["completion_tokens"])
