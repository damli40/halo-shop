"""Command line: build datasets and print the lazy-policy baselines. No Halo needed.

    python -m halo_shop build --n 1000 --seed 1 --split train --out data/train.jsonl
    python -m halo_shop build --n 20 --seed 1 --split train --out samples/train-20.jsonl --readable
    python -m halo_shop baselines --n 400 --seed 0
"""

import argparse
import json
import sys

from halo_shop.baselines import report
from halo_shop.scenarios import build_dataset


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m halo_shop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write a Halo dataset as JSONL")
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--split", choices=["train", "heldout"], required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--readable", action="store_true", help="add page texts and the decision for human readers")
    r = sub.add_parser("baselines", help="mean reward of each lazy policy")
    r.add_argument("--n", type=int, default=400)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--split", choices=["train", "heldout"], default="train")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        rows = build_dataset(a.n, a.seed, a.split, a.out, readable=a.readable)
        print("wrote %d rows to %s" % (len(rows), a.out))
    else:
        print(json.dumps(report(a.n, a.seed, a.split), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
