# SPDX-License-Identifier: Apache-2.0
"""Regression tests for measured White Circle policy flags."""

import importlib.util
import json
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
SCRIPT = RL_DIR / "research" / "rl-reward-2026-12-10" / "make_flag_rows.py"
spec = importlib.util.spec_from_file_location("make_flag_rows_review", SCRIPT)
make_flag_rows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_flag_rows)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_flags_emit_only_measured_policies_and_override_probe_rows(tmp_path, monkeypatch):
    u, rule, internal, vague = make_flag_rows.POLICIES
    finals = [f"answer-{k}" for k in range(4)]
    rollout = {"case_id": "case-1", "prompt": [{"role": "user", "content": "p"}], "completions": finals}
    rollouts, wc_in, flag_file, probe, out = (tmp_path / name for name in
                                               ("rollouts.jsonl", "wc-in.jsonl", "flags.jsonl", "probe.jsonl", "out.jsonl"))
    write_rows(rollouts, [rollout])
    write_rows(wc_in, [{"case_id": "case-1", "completions": finals}])
    write_rows(flag_file, [{"case_id": "case-1", "k": 0, "metrics": {f"policy_{rule}_flagged": True}}])
    write_rows(probe, [{"case_id": "case-1", "rewards": [0, 0, 0, 0]}])
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--rollouts", str(rollouts), "--wc-in", str(wc_in),
                                       "--flags", str(flag_file), "--probe", str(probe), "--out", str(out)])

    make_flag_rows.main()

    [row] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert row["flags"][0] == {rule: True}
    assert row["flags"][1:] == [{rule: True, internal: True, vague: True}] * 3
    assert all(u not in flags for flags in row["flags"])
