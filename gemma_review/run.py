"""Reproduce the Gemma fund-review experiment with public, pinned artifacts."""

import argparse, gzip, hashlib, json, os, shutil, statistics, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "yankaled/halo-gemma-fund-review"
ARMS = ("vanilla", "sft", "control", "hybrid2")
SEEDS = (428, 429, 430)


def fetch(kind, local):
    if local is not None:
        return local.resolve()
    from huggingface_hub import snapshot_download

    rev = json.loads((HERE / "revisions.json").read_text())[kind]
    return Path(snapshot_download(repo_id=REPO, repo_type=kind, revision=rev, token=False, max_workers=4))


def call(root, *cmd):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(HERE.parent), os.environ.get("PYTHONPATH", "")]),
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(list(cmd), cwd=root, env=env, check=True)


def check_model(model):
    for name, digest in json.loads((HERE / "adapter_hashes.json").read_text()).items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Adapter hash mismatch for " + name)


def groups(root, source):
    call(root, sys.executable, HERE / "pack.py")
    call(root, sys.executable, HERE / "validate_groups.py")
    for name in ["hybrid.gz", "control.gz"]:
        with gzip.open(root / name) as new, gzip.open(source / name) as saved:
            assert new.read() == saved.read(), name


def summarize(path, seeds):
    rows = [json.loads((path / f"eval{seed}.json").read_text()) for seed in seeds]
    ids = set(rows[0]["per"])
    assert len(ids) == 100 and all(set(row["per"]) == ids for row in rows)
    summary = {
        k: statistics.mean(row["stats"][k] for row in rows)
        for k in ("correct", "macroF1", "complete_correct", "both_hit", "unsafe")
    }
    print(path.name, "mean per 100", json.dumps(summary), flush=True)
    return summary


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["replay", "evaluate", "train", "sft", "audit"])
    p.add_argument("--model", choices=[*ARMS, "both", "all"], default="both")
    p.add_argument("--arm", choices=["hybrid2", "control"], default="hybrid2")
    p.add_argument("--seed", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if len(args.seed) != len(set(args.seed)):
        p.error("Repeated seed")
    source = fetch("dataset", args.data_dir)
    root = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="gemma-fund-"))
    if args.out:
        root.mkdir(parents=True, exist_ok=False)
    print("Working directory", root, flush=True)
    for name in ["sft", "rl", "evaluation", "runs", "sampleb0", "sampleb1"]:
        shutil.copytree(source / name, root / name)
    for name in ["starts.json", "pool.json", "sent", "ratings.jsonl", "reference.jsonl"]:
        shutil.copyfile(source / name, root / name)
    if args.action == "sft":
        config = (HERE / "sft/gemma.yaml").read_text().replace("/tmp/q4/", str(root / "sft") + "/")
        (root / "sft/gemma.yaml").write_text(config)
        call(root, "halo", "launch", "sft", "sft/gemma.yaml")
        return
    if args.action == "audit":
        call(root, sys.executable, HERE / "replay_rollouts.py")
        assert json.loads((root / "pool.json").read_text()) == json.loads((source / "pool.json").read_text())
    if args.action in ("replay", "train", "audit"):
        groups(root, source)
    if args.action == "audit":
        return
    if args.action == "train" or (args.action == "evaluate" and args.model != "vanilla"):
        model = fetch("model", args.model_dir)
        check_model(model)
    if args.action == "train":
        shutil.copytree(model / "initial", root / "initial")
        shutil.copyfile(
            root / ("control.gz" if args.arm == "control" else "hybrid.gz"), root / "groups.jsonl.gz"
        )
        shutil.copyfile(HERE / "optimize.py", root / "optimize.py")
        call(root, sys.executable, "optimize.py")
        return
    if args.action == "replay" or args.model == "all":
        arms = ARMS
    else:
        arms = ("vanilla", "hybrid2") if args.model == "both" else (args.model,)
    summary = {}
    for arm in arms:
        folder = root / "runs" / arm if args.action == "replay" else root / arm
        cmd = [sys.executable, HERE / "evaluate.py", "--out", folder, "--seed", *map(str, args.seed)]
        if args.action == "evaluate":
            cmd += ["--generate"]
            if arm != "vanilla":
                cmd += ["--adapter", model / {"sft": "initial", "control": "control", "hybrid2": ""}[arm]]
        call(root, *cmd)
        summary[arm] = summarize(folder, args.seed)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.action == "replay" and tuple(args.seed) == SEEDS:
        for arm, (accuracy, f1) in zip(ARMS, [(22, 16.93), (43, 40.81), (43.33, 41.89), (47, 45.72)]):
            assert round(summary[arm]["correct"], 2) == accuracy
            assert round(summary[arm]["macroF1"], 2) == f1


if __name__ == "__main__":
    main()
