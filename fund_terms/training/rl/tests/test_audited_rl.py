# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the audited pipeline using a recording chat client."""

import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audited_rl as rl  # noqa: E402

MODEL = "audited-test"
REVISION = "a" * 40
ANSWER = '  {"overall":"approvable","findings":[]}\n'
BLANK = "\t \n"
FLAGS = {"vague": True, "irrelevant": False, "unsupported": True}


def write_rows(path, rows):
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def measure(prompt, finals):
    return len(prompt[0]["content"]), [len(final) + 1 for final in finals]


class ChatClient:
    base_url = "http://mock.invalid/v1"

    def __init__(self):
        self.requests = []
        self.reply_fields = {}
        self.finish = "stop"

    def __enter__(self):
        return self

    def __exit__(self, *_errors):
        pass

    def post(self, url, *, json):
        self.requests.append((url, json))
        answer = BLANK if json["seed"] == 43 else ANSWER
        return Mock(
            json=Mock(
                return_value={
                    "model": MODEL,
                    "choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": self.finish}],
                    **self.reply_fields,
                }
            )
        )


class AuditedPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.train = root / "train.jsonl"
        self.prompts = root / "prompts.jsonl"
        self.rollouts = root / "rollouts.jsonl"
        self.manifest = Path(f"{self.rollouts}.manifest.json")
        self.wc = root / "wc.jsonl"
        self.out = root / "groups"
        self.export = root / "checkpoint"
        self.export.mkdir()
        (self.export / "config.json").write_text("{}", encoding="utf-8")

        with rl.DEFAULT_POOL.open(encoding="utf-8", newline="") as source:
            self.entries = list(csv.DictReader(source))
        self.cases = [
            {
                "id": entry["case_id"],
                "split": "train",
                "country": entry["country"],
                "messages": [
                    {"role": "user", "content": f"  Cláusula {index}\n"},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "overall": rl.STRATUM_VERDICT[entry["stratum"]],
                                "findings": [],
                                "fixture": "HIDDEN_REFERENCE",
                            }
                        ),
                    },
                ],
            }
            for index, entry in enumerate(self.entries)
        ]
        self.pin_train([*reversed(self.cases), self.cases[0]])

    def pin_train(self, rows):
        pin = patch.object(rl, "TRAIN_SHA256", write_rows(self.train, rows))
        pin.start()
        self.addCleanup(pin.stop)

    def run_cli(self, stage, *extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return rl.main([stage, "--train", str(self.train), "--blocks", "1", *map(str, extra)])

    def test_pool_order_hashes_duplicates_and_block_bounds(self):
        self.assertEqual(rl.load_pool(self.train, rl.DEFAULT_POOL, 1), self.cases[:48])
        self.assertEqual(rl.load_pool(self.train, rl.DEFAULT_POOL, 8), self.cases)
        for invalid in (True, 1.0, "1", 0, 9):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "blocks"):
                rl.load_pool(self.train, rl.DEFAULT_POOL, invalid)

        edited_pool = self.train.with_name("edited.csv")
        edited_pool.write_bytes(rl.DEFAULT_POOL.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "pool SHA-256"):
            rl.load_pool(self.train, edited_pool, 1)
        write_rows(self.train, self.cases)
        with self.assertRaisesRegex(ValueError, "train SHA-256"):
            rl.load_pool(self.train, rl.DEFAULT_POOL, 1)
        for rows, message in (
            ([*self.cases, {**self.cases[0], "extra": True}], "conflicting duplicate"),
            ([{**self.cases[0], "split": "validation"}, *self.cases[1:]], "train split"),
            (self.cases[1:], "missing"),
        ):
            with self.subTest(message=message):
                self.pin_train(rows)
                with self.assertRaisesRegex(ValueError, message):
                    rl.load_pool(self.train, rl.DEFAULT_POOL, 1)

    def test_strict_collect_and_atomic_paired_merge(self):
        import build_groups  # noqa: PLC0415
        import collect_rollouts  # noqa: PLC0415
        import httpx  # noqa: PLC0415

        self.assertEqual(self.run_cli("export", "--out", self.prompts), 0)
        expected = read_rows(self.prompts)
        self.assertEqual(expected, [{"case_id": row["id"], "prompt": row["messages"][:1]} for row in self.cases[:48]])
        self.assertNotIn("HIDDEN_REFERENCE", self.prompts.read_text(encoding="utf-8"))

        checkpoint_args = [
            "--model",
            MODEL,
            "--revision",
            REVISION,
            "--model-dir",
            self.export,
            "--export-sha256",
            collect_rollouts.export_digest(self.export),
        ]
        collect_args = [
            *checkpoint_args,
            "--prompts",
            self.prompts,
            "--out",
            self.rollouts,
            "--base-url",
            ChatClient.base_url,
        ]
        merge_args = [*checkpoint_args, "--rollouts", self.rollouts, "--wc-scored", self.wc, "--out-dir", self.out]

        scorer = ModuleType("audited_score")

        def task_score(prompt, gold, answer):
            self.assertEqual(gold["fixture"], "HIDDEN_REFERENCE")
            self.assertEqual(answer, ANSWER)
            reward = 0.0 if prompt == expected[0]["prompt"][0]["content"] else 1.0
            return {"reward": reward, "L": 0, "M": 0, "U": 0, "valid": True, "correct": bool(reward)}

        scorer.task_score = Mock(side_effect=task_score)
        scorer.policy_reward = Mock(
            side_effect=lambda reward, flags: max(0, reward - 0.2) if any(flags.values()) else reward
        )
        client = ChatClient()
        with (
            patch.object(httpx, "Client", return_value=client),
            patch.object(build_groups, "halo_measurer", return_value=measure) as measurer,
            patch.dict(sys.modules, {"audited_score": scorer}),
            patch("audited_wc.verify_receipts", return_value={"fixture": True}),
        ):
            write_rows(self.prompts, list(reversed(expected)))
            self.assertEqual(self.run_cli("collect", *collect_args), 2)
            self.assertEqual(client.requests, [])
            write_rows(self.prompts, expected)
            self.assertEqual(self.run_cli("collect", *collect_args, "--revision", "main"), 2)
            self.assertEqual(self.run_cli("collect", *collect_args, "--export-sha256", "0" * 64), 2)
            self.assertEqual(client.requests, [])

            for changed, finish in (
                ({"model": "other"}, "stop"),
                ({"seed": 99}, "stop"),
                ({"revision": "b" * 40}, "stop"),
                ({}, "length"),
            ):
                client.reply_fields, client.finish = changed, finish
                self.assertEqual(self.run_cli("collect", *collect_args), 2)
                self.assertEqual(len(client.requests), 1)
                self.assertFalse(self.rollouts.exists() or self.manifest.exists())
                client.requests.clear()

            client.reply_fields, client.finish = {}, "stop"
            self.assertEqual(self.run_cli("collect", *collect_args), 0)
            self.assertEqual(len(client.requests), 48 * 4)
            for index, (url, request) in enumerate(client.requests):
                self.assertEqual(url, ChatClient.base_url + "/chat/completions")
                self.assertEqual(
                    request,
                    {
                        "model": MODEL,
                        "messages": expected[index // 4]["prompt"],
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "max_tokens": 6128,
                        "n": 1,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "seed": 42 + index % 4,
                    },
                )

            rollouts = read_rows(self.rollouts)
            provenance = read_rows(self.manifest)[0]
            wc = [
                {
                    "case_id": row["case_id"],
                    "digest": hashlib.sha256(
                        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "flags": [FLAGS, None, FLAGS, FLAGS],
                }
                for row in rollouts
            ]
            for bad_wc in (
                wc[:-1],
                [wc[1], wc[0], *wc[2:]],
                [{**wc[0], "flags": [FLAGS, FLAGS, FLAGS, FLAGS]}, *wc[1:]],
                [{**wc[0], "flags": [None, None, FLAGS, FLAGS]}, *wc[1:]],
                [{**wc[0], "flags": [{**FLAGS, "vague": 1}, None, FLAGS, FLAGS]}, *wc[1:]],
                [{**wc[0], "digest": "0" * 64}, *wc[1:]],
            ):
                write_rows(self.wc, bad_wc)
                self.assertEqual(self.run_cli("merge", *merge_args), 2)
                self.assertFalse(self.out.exists())
                scorer.task_score.reset_mock()

            write_rows(self.wc, wc)
            original_rollouts = self.rollouts.read_bytes()
            for bad_rollouts in (
                [rollouts[1], rollouts[0], *rollouts[2:]],
                rollouts[:-1],
                [{**rollouts[0], "revision": "b" * 40}, *rollouts[1:]],
                [{**rollouts[0], "seeds": [42.0, 43, 44, 45]}, *rollouts[1:]],
            ):
                changed_digest = write_rows(self.rollouts, bad_rollouts)
                self.assertEqual(self.run_cli("merge", *merge_args), 2)
                write_rows(self.manifest, [{**provenance, "rollouts_sha256": changed_digest}])
                self.assertEqual(self.run_cli("merge", *merge_args), 2)
                self.assertFalse(self.out.exists())
            self.rollouts.write_bytes(original_rollouts)
            write_rows(self.manifest, [provenance])
            scorer.task_score.reset_mock()

            measurer.return_value = lambda prompt, finals: (92_161, [1] * len(finals))
            self.assertEqual(self.run_cli("merge", *merge_args), 2)
            measurer.return_value = lambda prompt, finals: (1, [6_145] * len(finals))
            self.assertEqual(self.run_cli("merge", *merge_args), 2)
            self.assertFalse(self.out.exists())
            scorer.task_score.assert_not_called()

            measurer.return_value = measure
            self.assertEqual(self.run_cli("merge", *merge_args), 0)
            self.assertEqual(scorer.task_score.call_count, 48 * 3)

        target, _ = build_groups.resolve_generation(self.out)
        a, b = read_rows(target / "arm_a.jsonl"), read_rows(target / "arm_b.jsonl")
        self.assertEqual(len(a), 48)
        self.assertEqual(len(b), 48)
        for index, (expected_row, row_a, row_b) in enumerate(zip(expected, a, b, strict=True)):
            history = [[{"role": "assistant", "content": answer}] for answer in [ANSWER, BLANK, ANSWER, ANSWER]]
            base = {"prompt": expected_row["prompt"], "completions": history}
            rewards_a = [1, 0, 1, 1] if index else [0] * 4
            rewards_b = [0.8, 0, 0.8, 0.8] if index else [0] * 4
            self.assertEqual(row_a, {**base, "rewards": rewards_a})
            self.assertEqual(row_b, {**base, "rewards": rewards_b})
        report = json.loads((target / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["case_ids"], [entry["case_id"] for entry in expected])
        self.assertEqual(report["paired_sha256"]["arm_a"], report["paired_sha256"]["arm_b"])
        self.assertEqual(report["policy_counts"]["BR"]["blank"], 24)
        self.assertEqual(report["policy_counts"]["US"]["scored"], 72)
        self.assertEqual(report["coverage"]["BR"]["not_approvable"], 8)

    def test_legacy_collector_keeps_unseeded_request_and_shape(self):
        from collect_rollouts import collect_case  # noqa: PLC0415

        client = ChatClient()
        client.reply_fields = {"model": None}
        client.finish = "length"
        case = self.cases[0]
        case["messages"][1]["content"] = '{"overall":"approvable","findings":[]}'
        original_post = client.post

        def legacy_post(url, *, json):
            self.assertNotIn("seed", json)
            self.assertNotIn("revision", json)
            response = original_post(url, json={**json, "seed": None})
            return response

        client.post = legacy_post
        row = collect_case(client, case, model=MODEL, group_size=1)
        self.assertEqual(
            set(row),
            {"case_id", "stratum", "prompt", "completions", "finish_reasons", "model", "chat_template_kwargs"},
        )
        self.assertEqual(row["completions"], [ANSWER])
        self.assertEqual(row["finish_reasons"], ["length"])


if __name__ == "__main__":
    unittest.main()


def test_resume_completed_groups(tmp_path, monkeypatch):
    import collect_rollouts  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    calls = []

    def sample(client, case_id, prompt, **kwargs):
        calls.append(case_id)
        if calls == ["a", "b"]:
            raise ValueError("simulated stop")
        return {
            "case_id": case_id,
            "prompt": prompt,
            "model": MODEL,
            "revision": REVISION,
            "seeds": list(rl.SEEDS),
            "finish_reasons": ["stop"] * 4,
            "completions": [ANSWER] * 4,
        }

    monkeypatch.setattr(collect_rollouts, "collect_prompt", sample)
    prompts = [{"case_id": name, "prompt": [{"role": "user", "content": name}]} for name in ("a", "b")]
    out = tmp_path / "out"
    args = {"model": MODEL, "revision": REVISION, "export_sha256": "d" * 64, "measurer": measure}
    with pytest.raises(ValueError, match="simulated"):
        rl.collect(None, prompts, out, **args)
    assert not out.exists()
    rl.collect(None, prompts, out, **args)
    assert calls == ["a", "b", "b"]
