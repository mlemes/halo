"""Single GPU evaluator. With no --generate, replay saved outputs without a GPU."""

import argparse, json, gzip
from pathlib import Path
from grade import analyze
from sample import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--seed", type=int, nargs="+", default=[428, 429, 430])
    a = p.parse_args()
    modes = ["eval" + str(n) for n in a.seed]
    if a.generate:
        a.out.mkdir(exist_ok=True)
        assert all(not (a.out / m).exists() for m in modes)

        def save(n, d):
            with gzip.open(a.out / n, "xt") as f:
                json.dump(d, f)

        run(Path("evaluation"), save, a.adapter, modes)
    for mode in modes:
        r = analyze(a.out, mode)
        print(mode, r["stats"])
        (a.out / (mode + ".json")).write_text(json.dumps(r))


if __name__ == "__main__":
    main()
