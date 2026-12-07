"""Run the White Circle stage through Halo's offline-GRPO CLI with a fake API client."""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
CASES = [json.loads(x) for x in (ROOT / "fixtures" / "cases.jsonl").read_text().splitlines()]
HALO_SCRIPT = REPO / "scripts" / "before_training" / "score_offline_grpo.py"
pytestmark = pytest.mark.skipif(not HALO_SCRIPT.is_file(), reason="needs the Halo checkout this package lives in")

WRAPPER = '''
import importlib.util
import json
import runpy
import sys
from types import ModuleType, SimpleNamespace

sys.path.insert(0, {repo!r})
# The offline scorer uses no tensors. Skip Halo's training initialization when the training stack is absent.
if any(importlib.util.find_spec(name) is None for name in ("torch", "transformers")):
    halo = ModuleType("halo")
    halo.__path__ = [{halo_dir!r}]
    sys.modules["halo"] = halo
if importlib.util.find_spec("transformers") is None:
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = None  # imported by the unused reward-model backend
    sys.modules["transformers"] = transformers

class FakeClient:
    def __init__(self, **kwargs):
        assert kwargs["environment_id"] == "test-env"
        self.events = self

    async def check_many(self, events, *, external_session_id):
        prompt, completion = events
        assert prompt.role == "user" and completion.role == "assistant"
        with open({seen!r}, "a", encoding="utf-8") as f:
            f.write(json.dumps({{"prompt": prompt.content, "completion": completion.content}}) + "\\n")
        dropped = {drop!r} and "DROP" in completion.content
        outcome = SimpleNamespace(name="Policy", flagged=False)
        result = SimpleNamespace(
            event_id=completion.event_id,
            status="failed" if dropped else "completed",
            note="temporary outage" if dropped else None,
            flagged=False,
            policies={{"policy": outcome}},
        )
        return SimpleNamespace(results=[result])

    async def close(self):
        pass

sdk = ModuleType("whitecircle")
sdk.AsyncWhiteCircle = FakeClient
sdk.Event = SimpleNamespace
sdk.APIStatusError = type("APIStatusError", (Exception,), {{}})
sys.modules["whitecircle"] = sdk
sys.argv[0] = {script!r}
runpy.run_path({script!r}, run_name="__main__")
'''


def halo_command(tmp, drop=False):
    pytest.importorskip("openai", reason="Halo's scorers share the OpenAI SDK")
    wrapper = tmp / "wrap.py"
    wrapper.write_text(WRAPPER.format(repo=str(REPO), halo_dir=str(REPO / "halo"), script=str(HALO_SCRIPT),
                                      seen=str(tmp / "seen.jsonl"), drop=drop))
    return [sys.executable, str(wrapper)]


def run_fteval(tmp, raw_for_first=None, drop=False):
    cases = CASES[:2]
    (tmp / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    with (tmp / "pred.jsonl").open("w") as f:
        for i, c in enumerate(cases):
            raw = raw_for_first if (i == 0 and raw_for_first) else c["messages"][1]["content"]
            f.write(json.dumps({"case_id": c["id"], "seed": 0, "raw": raw}) + "\n")
    (tmp / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"backend": "mock", "mock_predictions": "pred.jsonl", "hf_repo": "org/m"}}}))
    (tmp / "policy.yaml").write_text(yaml.safe_dump({"rewards": [
        {"source": "whitecircle", "environment_id": "test-env", "policies": ["policy"], "weight": 0.25},
    ]}))
    (tmp / "eval.yaml").write_text(yaml.safe_dump({"dataset": "cases.jsonl", "seeds": [0], "baseline": "m",
                                                   "whitecircle": {"enabled": True, "command": [*halo_command(tmp, drop), "policy.yaml"]}}))
    out = tmp / "run"
    p = subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp / "eval.yaml"), "--models-file", str(tmp / "models.yaml"),
                        "--models", "m", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "WHITECIRCLE_API_KEY": "test-only"})
    assert p.returncode == 0, p.stderr
    return out, cases


def test_halo_reads_the_fteval_input_and_fteval_reads_halos_output(tmp_path):
    out, cases = run_fteval(tmp_path)
    partner = json.loads((out / "report.json").read_text())["models"]["m"]["partner"]
    assert "whitecircle_error" not in partner, partner
    assert partner["whitecircle_policy_score"] == 0.25 and partner["whitecircle_scored"] == 1.0
    rows = [json.loads(x) for x in (out / "whitecircle" / "m.input.jsonl").read_text().splitlines()]
    assert all(set(r) == {"id", "prompt", "completions"} and len(r["completions"]) == 1 for r in rows)
    halo_out = [json.loads(x) for x in (out / "whitecircle" / "m.output.jsonl").read_text().splitlines()]
    assert [r["id"] for r in halo_out] == [r["id"] for r in rows] and all(len(r["rewards"]) == 1 for r in halo_out)
    seen = [json.loads(x) for x in (tmp_path / "seen.jsonl").read_text().splitlines()]
    assert seen[0]["completion"] == "ready"  # Halo's launch probe
    assert [s["prompt"] for s in seen[1:]] == [c["messages"][0]["content"] for c in cases]
    assert [s["completion"] for s in seen[1:]] == [row["completions"][0] for row in rows]


def test_a_completion_halo_drops_leaves_the_mean_withheld(tmp_path):
    out, _ = run_fteval(tmp_path, raw_for_first="DROP me", drop=True)
    partner = json.loads((out / "report.json").read_text())["models"]["m"]["partner"]
    assert partner.get("whitecircle_scored") == 0.5
    assert "whitecircle_policy_score" not in partner and "whitecircle_error" in partner


def test_the_documented_whitehalo_command_mounts_the_score_files(tmp_path):
    from fteval.__main__ import white_circle_command
    cmd = white_circle_command(["whitehalo", "run", "score-offline-grpo", "--", "whitecircle.yaml"], tmp_path / "i.jsonl", tmp_path / "o.jsonl")
    split = cmd.index("--")
    assert cmd[:split] == ["whitehalo", "run", "score-offline-grpo", "--mount", f"{tmp_path}:{tmp_path}"]
    assert cmd[split + 1:] == ["whitecircle.yaml", "--input", str(tmp_path / "i.jsonl"), "--output", str(tmp_path / "o.jsonl")]
