"""White Circle conversation conversion and optional live scoring.

Run only on fresh rollouts with an explicit budget and policies configured.
The competition replay uses the saved scores and never calls this script.
"""

from pathlib import Path
import os, json, sys
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
from halo.rewards.terms import WhiteCircleTerm, WhiteCircleRegion, View


def read(p):
    return json.loads(Path(p).read_text())


import re, gzip, asyncio

pool = read("pool.json")
states = {k: s for i in range(2) for k, s in json.load(gzip.open(f"sampleb{i}/rollouts")).items()}


def mask(s):
    return re.sub(
        r"(?i)\b(?:\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}|\d{3}\.?\d{3}\.?\d{3}-?\d{2}|[\w.-]+@[\w.-]+|https?://\S+)",
        "[oculto]",
        s,
    )


def convert(m):
    a = [dict(role="user", content=mask(m[0]["content"]))]
    for j in range(1, len(m) - 1, 2):
        text = m[j]["content"]
        cid = "c" + str(j)
        z = re.fullmatch(r"BUSCAR ([FR])[: ]+([^\n]{2,160})", text.strip())
        if z:
            name, args = "buscar", dict(source=z[1], query=mask(z[2]))
        else:
            name, args = "ler", dict(code=text.strip().split()[-1])
        a += [
            dict(
                role="assistant",
                content="",
                tool_calls=[dict(id=cid, type="function", function=dict(name=name, arguments=args))],
            ),
            dict(role="tool", name=name, tool_call_id=cid, content=mask(m[j + 1]["content"])),
        ]
    a.append(dict(role="assistant", content=mask(m[-1]["content"])))
    s = samples_from_completions([a[:1]], [a[1:]])[0]
    e, ids = conversation_events(s, View.FULL)
    assert len(ids) == len(m) // 2 and len(e) == len(m)
    return s, len(e)


samples = {z["key"]: convert(states[z["key"]]["messages"]) for group in pool.values() for z in group}
events = sum(v for _, v in samples.values())
print("groups", len(pool), "events", events, "conservative", events * 0.0025, flush=True)


async def run():
    env = os.environ["WHITE_CIRCLE_ENVIRONMENT_ID"]
    if events > int(os.getenv("REVIEW_MAX_EVENTS", "0")):
        raise ValueError("Explicit event budget required")
    if Path("ratings.jsonl").exists() or Path("sent").exists():
        raise FileExistsError("Use an empty scoring directory with fresh rollouts")
    judge = WhiteCircleScorer(
        WhiteCircleTerm(
            name="review",
            view=View.FULL,
            environment_id=env,
            region=WhiteCircleRegion("us"),
            checklist=tuple(read("ids.json")),
            max_concurrency=3,
            max_retries=0,
            request_timeout=60.0,
        )
    )
    done = (
        set(x.split()[0] for x in Path("sent").read_text().splitlines()) if Path("sent").exists() else set()
    )
    queue = iter(k for k in samples if k not in done)

    async def one(k):
        s, n = samples[k]
        with open("sent", "a") as f:
            print(k, n, file=f)
        r = await judge.score_one(s)
        if r.score is None:
            print(
                "error",
                [
                    x
                    for x in [
                        "429",
                        "rate",
                        "timeout",
                        "no policy",
                        "401",
                        "403",
                        "500",
                        "failed",
                        "uncovered",
                        "no result",
                        "invalid",
                        "condition",
                        "400",
                        "inactive",
                        "connect",
                        "limit",
                        "missing",
                    ]
                    if x in str(r.error).lower()
                ],
                flush=True,
            )
            raise ValueError()
        with open("ratings.jsonl", "a") as f:
            print(json.dumps([k, r.score, r.detail]), file=f)
        print(k, r.score, flush=True)

    async def consume():
        for k in queue:
            await one(k)

    try:
        if not done:
            await one(next(queue))
        await asyncio.wait_for(asyncio.gather(consume(), consume()), 1400)
    finally:
        await judge.aclose()


if "run" in sys.argv:
    try:
        asyncio.run(run())
    except Exception as e:
        print(type(e).__name__)
        sys.exit(1)
