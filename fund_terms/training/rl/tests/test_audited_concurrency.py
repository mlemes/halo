# SPDX-License-Identifier: Apache-2.0
"""Offline tests for bounded concurrent sampling in audited_rl.collect and `collect --concurrency`."""

import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audited_rl as rl  # noqa: E402

MODEL = "audited-test"
REVISION = "a" * 40
ANSWER = '  {"overall":"approvable","findings":[]}\n'
PINS = {"model": MODEL, "revision": REVISION, "export_sha256": "d" * 64}


def make_prompts(count):
    return [{"case_id": f"c{i:02d}", "prompt": [{"role": "user", "content": f"clause {i}"}]} for i in range(count)]


def group(case_id, prompt):
    return {
        "case_id": case_id,
        "prompt": prompt,
        "model": MODEL,
        "revision": REVISION,
        "seeds": list(rl.SEEDS),
        "finish_reasons": ["stop"] * 4,
        "completions": [f"{ANSWER}{case_id}-{i}" for i in range(4)],
    }


def plain_measure(prompt, finals):
    return len(prompt[0]["content"]), [len(final) + 1 for final in finals]


class Recorder:
    """Thread-safe fake collect_prompt that tracks calls and in-flight overlap."""

    def __init__(self, *, delay=None, barrier=None, fail=None, on_call=None):
        self.lock = threading.Lock()
        self.calls = []
        self.kwargs = []
        self.active = 0
        self.peak = 0
        self.delay = delay or (lambda case_id: 0.0)
        self.barrier = barrier
        self.fail = fail
        self.on_call = on_call

    def __call__(self, client, case_id, prompt, **kwargs):
        with self.lock:
            self.calls.append(case_id)
            self.kwargs.append((case_id, kwargs))
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.on_call:
                self.on_call(case_id)
            if self.barrier is not None:
                self.barrier.wait(timeout=10)
            time.sleep(self.delay(case_id))
            if self.fail and self.fail(case_id):
                raise ValueError(f"simulated failure {case_id}")
            return group(case_id, prompt)
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def patch_sampler(monkeypatch):
    import collect_rollouts  # noqa: PLC0415

    def install(sampler):
        monkeypatch.setattr(collect_rollouts, "collect_prompt", sampler)
        return sampler

    return install


def run(prompts, out, *, concurrency=None, measurer=plain_measure):
    extra = {} if concurrency is None else {"concurrency": concurrency}
    rl.collect(None, prompts, out, measurer=measurer, **PINS, **extra)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_default_concurrency_is_one_and_sequential(tmp_path, patch_sampler):
    prompts = make_prompts(5)
    sampler = patch_sampler(Recorder(delay=lambda _c: 0.01))
    run(prompts, tmp_path / "out")
    assert sampler.calls == [p["case_id"] for p in prompts]
    assert sampler.peak == 1


@pytest.mark.parametrize("concurrency", [1, 2, 7, 32])
def test_valid_bounds_produce_ordered_rows(tmp_path, patch_sampler, concurrency):
    prompts = make_prompts(10)
    patch_sampler(Recorder())
    out = tmp_path / "out"
    run(prompts, out, concurrency=concurrency)
    assert [row["case_id"] for row in read_lines(out)] == [p["case_id"] for p in prompts]
    assert Path(f"{out}.manifest.json").exists()


@pytest.mark.parametrize("bad", [0, -1, 33, 100, True, False, 2.0, "4", None])
def test_invalid_concurrency_rejected_before_any_work(tmp_path, patch_sampler, bad):
    sampler = patch_sampler(Recorder())
    measured = []

    def measurer(prompt, finals):
        measured.append(1)
        return plain_measure(prompt, finals)

    out = tmp_path / "out"
    with pytest.raises((ValueError, TypeError)):
        rl.collect(None, make_prompts(3), out, concurrency=bad, measurer=measurer, **PINS)
    assert sampler.calls == []
    assert not out.exists()
    assert not Path(f"{out}.manifest.json").exists()


@pytest.mark.parametrize("concurrency", [2, 4, 8])
def test_independent_groups_overlap_up_to_bound(tmp_path, patch_sampler, concurrency):
    # A barrier of `concurrency` parties only releases if that many requests are in flight together.
    sampler = patch_sampler(Recorder(barrier=threading.Barrier(concurrency)))
    run(make_prompts(concurrency * 2), tmp_path / "out", concurrency=concurrency)
    assert sampler.peak == concurrency


def test_never_exceeds_bound(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder(delay=lambda _c: 0.02))
    run(make_prompts(24), tmp_path / "out", concurrency=3)
    assert 1 < sampler.peak <= 3
    assert sorted(sampler.calls) == [p["case_id"] for p in make_prompts(24)]  # each group sampled exactly once


def test_concurrency_one_does_not_overlap(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder(delay=lambda _c: 0.01))
    run(make_prompts(6), tmp_path / "out", concurrency=1)
    assert sampler.peak == 1


def test_uses_collect_prompt_per_group_with_ordered_seeds(tmp_path, patch_sampler):
    prompts = make_prompts(6)
    sentinel = object()
    sampler = patch_sampler(Recorder())
    rl.collect(sentinel, prompts, tmp_path / "out", measurer=plain_measure, **PINS, concurrency=4)
    assert sorted(case for case, _ in sampler.kwargs) == sorted(p["case_id"] for p in prompts)
    for _case, kwargs in sampler.kwargs:
        assert kwargs["seeds"] == rl.SEEDS
        assert kwargs["group_size"] == len(rl.SEEDS)
        assert kwargs["model"] == MODEL
        assert kwargs["revision"] == REVISION
        assert kwargs["temperature"] == rl.TEMPERATURE
        assert kwargs["top_p"] == rl.TOP_P
        assert kwargs["max_tokens"] == rl.GENERATION_LIMIT


def test_real_collect_prompt_requests_keep_seed_order_per_group(tmp_path):
    lock = threading.Lock()
    seen = {}
    peak = {"active": 0, "now": 0}

    class Client:
        def post(self, url, *, json):  # noqa: A002
            content = json["messages"][0]["content"]
            with lock:
                seen.setdefault(content, []).append(json["seed"])
                peak["now"] += 1
                peak["active"] = max(peak["active"], peak["now"])
            time.sleep(0.01)
            with lock:
                peak["now"] -= 1
            return Mock(
                json=Mock(
                    return_value={
                        "model": MODEL,
                        "choices": [{"message": {"role": "assistant", "content": ANSWER}, "finish_reason": "stop"}],
                    }
                )
            )

    prompts = make_prompts(8)
    out = tmp_path / "out"
    rl.collect(Client(), prompts, out, measurer=plain_measure, **PINS, concurrency=4)
    assert len(seen) == 8
    assert all(seeds == list(rl.SEEDS) for seeds in seen.values())
    assert peak["active"] > 1
    assert all(row["seeds"] == list(rl.SEEDS) for row in read_lines(out))


def test_output_order_and_bytes_match_sequential_run(tmp_path, patch_sampler):
    prompts = make_prompts(12)
    # Later prompts finish first so completion order is the reverse of prompt order.
    delays = {p["case_id"]: 0.002 * (len(prompts) - i) for i, p in enumerate(prompts)}
    patch_sampler(Recorder(delay=lambda case_id: delays[case_id]))
    sequential, parallel = tmp_path / "seq", tmp_path / "par"
    run(prompts, sequential, concurrency=1)
    run(prompts, parallel, concurrency=8)
    assert [r["case_id"] for r in read_lines(parallel)] == [p["case_id"] for p in prompts]
    assert parallel.read_bytes() == sequential.read_bytes()
    assert Path(f"{parallel}.manifest.json").read_bytes() == Path(f"{sequential}.manifest.json").read_bytes()


def test_all_prompts_measured_before_any_request(tmp_path, patch_sampler):
    events = []
    lock = threading.Lock()

    def measurer(prompt, finals):
        with lock:
            events.append(("measure", prompt[0]["content"], len(finals)))
        return plain_measure(prompt, finals)

    def on_call(case_id):
        with lock:
            events.append(("request", case_id))

    patch_sampler(Recorder(on_call=on_call))
    prompts = make_prompts(6)
    run(prompts, tmp_path / "out", concurrency=4, measurer=measurer)
    kinds = [event[0] for event in events]
    first_request = kinds.index("request")
    premeasured = [e for e in events[:first_request] if e[0] == "measure" and e[2] == 0]
    assert sorted(e[1] for e in premeasured) == sorted(p["prompt"][0]["content"] for p in prompts)


def test_oversized_prompt_fails_before_any_request(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder())
    prompts = make_prompts(6)
    prompts[4]["prompt"][0]["content"] = "x" * (rl.MAX_PROMPT_TOKENS + 1)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="cap"):
        run(prompts, out, concurrency=4)
    assert sampler.calls == []
    assert not out.exists()


def test_measurer_is_never_entered_concurrently(tmp_path, patch_sampler):
    state = {"active": 0, "peak": 0, "calls": 0}
    lock = threading.Lock()

    def measurer(prompt, finals):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["calls"] += 1
        time.sleep(0.005)
        try:
            return plain_measure(prompt, finals)
        finally:
            with lock:
                state["active"] -= 1

    patch_sampler(Recorder(delay=lambda _c: 0.005))
    prompts = make_prompts(12)
    run(prompts, tmp_path / "out", concurrency=8, measurer=measurer)
    assert state["calls"] == 2 * len(prompts)  # one premeasure and one completion measure per group
    assert state["peak"] == 1


def test_failed_request_publishes_nothing(tmp_path, patch_sampler):
    patch_sampler(Recorder(fail=lambda case_id: case_id == "c05", delay=lambda _c: 0.005))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="simulated failure"):
        run(make_prompts(10), out, concurrency=4)
    assert not out.exists()
    assert not Path(f"{out}.manifest.json").exists()


def test_failure_does_not_start_unbounded_new_work(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder(fail=lambda case_id: case_id == "c00"))
    with pytest.raises(ValueError, match="simulated failure"):
        run(make_prompts(32), tmp_path / "out", concurrency=2)
    assert len(sampler.calls) < 32


def test_completed_groups_cached_and_resumed_after_failure(tmp_path, patch_sampler):
    prompts = make_prompts(6)
    done = set()
    done_lock = threading.Lock()

    class Flaky(Recorder):
        def __call__(self, client, case_id, prompt, **kwargs):
            if case_id == "c03":
                # fail only after every other in-flight sibling has finished sampling
                deadline = time.time() + 5
                while time.time() < deadline:
                    with done_lock:
                        if {"c00", "c01", "c02"} <= done:
                            break
                    time.sleep(0.005)
            try:
                return super().__call__(client, case_id, prompt, **kwargs)
            finally:
                with done_lock:
                    done.add(case_id)

    out = tmp_path / "out"
    first = patch_sampler(Flaky(fail=lambda case_id: case_id == "c03"))
    with pytest.raises(ValueError, match="simulated failure"):
        run(prompts, out, concurrency=4)
    assert not out.exists()
    cache_files = sorted(p.name for p in (tmp_path / "out.partial").rglob("*.json"))
    assert {"c00.json", "c01.json", "c02.json"} <= set(cache_files)
    assert "c03.json" not in cache_files
    sampled_first = set(first.calls)

    second = patch_sampler(Recorder(delay=lambda _c: 0.001))
    run(prompts, out, concurrency=4)
    assert not {"c00", "c01", "c02"} & set(second.calls)
    assert "c03" in second.calls
    assert sampled_first | set(second.calls) == {p["case_id"] for p in prompts}
    assert [r["case_id"] for r in read_lines(out)] == [p["case_id"] for p in prompts]


def test_resumed_output_bytes_equal_fresh_output(tmp_path, patch_sampler):
    prompts = make_prompts(8)
    patch_sampler(Recorder())
    fresh = tmp_path / "fresh"
    run(prompts, fresh, concurrency=1)

    resumed = tmp_path / "resumed"
    patch_sampler(Recorder(fail=lambda case_id: case_id == "c06"))
    with pytest.raises(ValueError):
        run(prompts, resumed, concurrency=4)
    patch_sampler(Recorder())
    run(prompts, resumed, concurrency=6)
    assert resumed.read_bytes() == fresh.read_bytes()
    assert Path(f"{resumed}.manifest.json").read_bytes() == Path(f"{fresh}.manifest.json").read_bytes()


def test_cache_is_scoped_to_output_path_across_concurrency(tmp_path, patch_sampler):
    prompts = make_prompts(5)
    patch_sampler(Recorder(fail=lambda case_id: case_id == "c04"))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        run(prompts, out, concurrency=1)
    patch_sampler(Recorder())
    run(prompts, out, concurrency=1)
    out2 = tmp_path / "out2"
    sampler = patch_sampler(Recorder())
    run(prompts, out2, concurrency=8)
    assert len(sampler.calls) == len(prompts)  # different output path has its own cache


def test_existing_output_still_refused_with_concurrency(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder())
    out = tmp_path / "out"
    out.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(make_prompts(3), out, concurrency=4)
    assert sampler.calls == []
    assert out.read_text(encoding="utf-8") == "old"
    out.unlink()
    Path(f"{out}.manifest.json").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(make_prompts(3), out, concurrency=4)
    assert sampler.calls == []


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update(seeds=[1, 2, 3, 4]), "seeds"),
        (lambda row: row.update(finish_reasons=["stop", "stop", "length", "stop"]), "finish"),
        (lambda row: row.update(model="other"), "model"),
        (lambda row: row.update(completions=["a", "b"]), "completion"),
    ],
)
def test_invalid_rollouts_still_rejected_concurrently(tmp_path, patch_sampler, mutate, message):
    class Bad(Recorder):
        def __call__(self, client, case_id, prompt, **kwargs):
            row = super().__call__(client, case_id, prompt, **kwargs)
            if case_id == "c02":
                mutate(row)
            return row

    patch_sampler(Bad())
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        run(make_prompts(6), out, concurrency=4)
    assert not out.exists()
    assert not Path(f"{out}.manifest.json").exists()


def test_corrupt_cached_group_still_rejected(tmp_path, patch_sampler):
    prompts = make_prompts(4)
    patch_sampler(Recorder(fail=lambda case_id: case_id == "c03"))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        run(prompts, out, concurrency=1)
    cached = next((tmp_path / "out.partial").rglob("c01.json"))
    row = json.loads(cached.read_text(encoding="utf-8"))
    row["model"] = "tampered"
    cached.write_text(json.dumps(row) + "\n", encoding="utf-8")
    patch_sampler(Recorder())
    with pytest.raises(ValueError, match="model"):
        run(prompts, out, concurrency=4)
    assert not out.exists()


# ------------------------------------------------------------------------------------------ CLI


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Drive `audited_rl.main collect` with the pool, checkpoint, measurer and HTTP client faked."""
    import httpx  # noqa: PLC0415

    cases = [
        {
            "id": f"c{i:02d}",
            "messages": [{"role": "user", "content": f"clause {i}"}, {"role": "assistant", "content": "{}"}],
        }
        for i in range(3)
    ]
    monkeypatch.setattr(rl, "_load_pool", lambda *_a, **_k: [({}, case) for case in cases])
    monkeypatch.setattr(rl, "_checkpoint", lambda *_a, **_k: None)
    fake = ModuleType("build_groups")
    fake.halo_measurer = lambda _dir: plain_measure
    fake.publish_arms = lambda *a, **k: 0
    monkeypatch.setitem(sys.modules, "build_groups", fake)
    monkeypatch.setattr(httpx, "Client", lambda **_kw: Mock(__enter__=lambda s: s, __exit__=lambda *a: None))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rl._prompts(cases)), encoding="utf-8")
    seen = []
    monkeypatch.setattr(rl, "collect", lambda *a, **k: seen.append(k.get("concurrency", "missing")))

    def invoke(*extra):
        argv = [
            "collect", "--train", str(tmp_path / "t"), "--blocks", "1",
            "--model", MODEL, "--revision", REVISION, "--model-dir", str(tmp_path),
            "--export-sha256", "d" * 64, "--prompts", str(prompts),
            "--out", str(tmp_path / "out"), "--base-url", "http://mock.invalid/v1", *map(str, extra),
        ]  # fmt: skip
        try:
            return rl.main(argv)
        except SystemExit as exit_:
            return exit_.code

    return invoke, seen


def test_cli_concurrency_defaults_to_one(cli):
    invoke, seen = cli
    assert invoke() == 0
    assert seen == [1]


@pytest.mark.parametrize("value", [1, 2, 16, 31, 32])
def test_cli_concurrency_accepts_inclusive_bounds(cli, value):
    invoke, seen = cli
    assert invoke("--concurrency", value) == 0
    assert seen == [value]


@pytest.mark.parametrize("value", ["0", "-1", "33", "64", "1.5", "abc", ""])
def test_cli_concurrency_rejects_out_of_range(cli, value):
    invoke, seen = cli
    assert invoke("--concurrency", value) == 2
    assert seen == []


def test_duplicate_ids_fail_before_sampling(tmp_path, patch_sampler):
    sampler = patch_sampler(Recorder())
    with pytest.raises(ValueError, match="duplicate"):
        run(make_prompts(1) * 2, tmp_path / "out", concurrency=2)
    assert not sampler.calls
