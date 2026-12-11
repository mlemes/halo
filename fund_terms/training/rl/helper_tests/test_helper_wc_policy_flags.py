# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for White Circle per-answer input preparation and resume."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

RL_DIR = Path(__file__).resolve().parents[1]
SCRIPT = RL_DIR / "research" / "rl-reward-2026-12-10" / "wc_policy_flags.py"


def load_script(monkeypatch):
    for name in ("yaml", "halo", "halo.rewards", "halo.rewards.composer", "halo.rewards.samples",
                 "halo.rewards.graders", "halo.rewards.graders.verifiable", "halo.rewards.terms"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["halo.rewards.composer"], "build_scorer", lambda term: None, raising=False)
    monkeypatch.setattr(sys.modules["halo.rewards.samples"], "ScoringSample", object, raising=False)
    monkeypatch.setattr(sys.modules["halo.rewards.graders.verifiable"], "RLVR_REWARD_SOURCES", (), raising=False)
    terms = sys.modules["halo.rewards.terms"]
    monkeypatch.setattr(terms, "parse_reward_terms", lambda *args: (), raising=False)
    monkeypatch.setattr(terms, "read_context_files", lambda value: value, raising=False)
    spec = importlib.util.spec_from_file_location("wc_policy_flags_helper_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rollouts_build_the_answer_only_white_circle_view_and_errors_retry(tmp_path, monkeypatch):
    module = load_script(monkeypatch)
    prompt = [{"role": "user", "content": "original context"}]
    rows = module.answer_only_rows([{"case_id": "c1", "prompt": prompt, "completions": ["answer"]}])

    assert rows[0]["case_id"] == "c1"
    assert rows[0]["prompt"] != prompt
    assert rows[0]["completions"] == [[{"role": "assistant", "content": "answer"}]]

    output = tmp_path / "flags.jsonl"
    output.write_text("".join(json.dumps(row) + "\n" for row in [
        {"case_id": "c1", "k": 0, "error": "temporary"},
        {"case_id": "c1", "k": 1, "error": None},
    ]), encoding="utf-8")
    assert module.completed_answers(output) == {("c1", 1)}
