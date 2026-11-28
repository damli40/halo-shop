"""Command line: build datasets and print the lazy-policy baselines. No Halo needed.

    python -m halo_shop build --n 1000 --seed 1 --split train --out data/train.jsonl
    python -m halo_shop build --n 20 --seed 1 --split train --out samples/train-20.jsonl --readable
    python -m halo_shop baselines                 # Markdown table over 20,000 train rows, seed 0
    python -m halo_shop baselines --json
    python -m halo_shop baselines --carryover     # the carry-over families' shortcut scores (10,000 cases per kind)
    python -m halo_shop demos --n 400 --seed 1 --out data/demos-400.jsonl   # SFT worked examples (warm start)
    python -m halo_shop demos --set format --n 400 --seed 17 --out data/format-demos-400.jsonl   # control arm
    python -m halo_shop evalset --seed 11 --out data/evalset.jsonl           # the held-out test cases
    python -m halo_shop evalset-carryover --seed 12 --out data/evalset-carryover.jsonl   # the carry-over test cases
    python -m halo_shop eval --evalset data/evalset.jsonl --base-url URL --model NAME --label base --out EPISODES
                                                   # score a served model (needs Halo; see halo_shop/evaluate.py)
"""

import argparse
import json
import sys

from halo_shop.baselines import report, table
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
    r = sub.add_parser("baselines", help="mean reward of each lazy policy, per kind and overall")
    r.add_argument("--n", type=int, default=20000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--split", choices=["train", "heldout"], default="train")
    r.add_argument("--json", action="store_true", help="print JSON instead of a Markdown table")
    r.add_argument("--carryover", action="store_true", help="score the shortcuts on the carry-over families instead")
    d = sub.add_parser("demos", help="write worked examples (SFT rows) for the warm start as JSONL")
    d.add_argument("--set", dest="demo_set", choices=["verify", "format"], default="verify",
                   help="verify: the warm start's examples (default); format: the control arm, no seller claims")
    d.add_argument("--n", type=int, default=400)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--table", action="store_true", help="also print the balance table")
    e = sub.add_parser("evalset", help="write the held-out evaluation cases (200 held-out + 200 train-kind) as JSONL")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--heldout-per-kind", type=int, default=100)
    e.add_argument("--train-per-kind", type=int, default=50)
    c = sub.add_parser("evalset-carryover", help="write the carry-over test cases (400 carry-over + 200 anchor) as JSONL")
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--per-kind", type=int, default=100)
    c.add_argument("--anchor-per-kind", type=int, default=100)
    v = sub.add_parser("eval", help="score one served model on an evalset (needs Halo and an OpenAI-compatible server)")
    v.add_argument("--evalset", required=True)
    v.add_argument("--out", required=True, help="episodes JSONL (appended to; one label per model)")
    v.add_argument("--label", required=True, help="short model label in the results, e.g. base, warm, rl")
    v.add_argument("--base-url", help="e.g. http://127.0.0.1:8000/v1")
    v.add_argument("--model", help="the served model name (vLLM: the id or folder path it was started with)")
    v.add_argument("--tries", type=int, default=2)
    v.add_argument("--concurrency", type=int, default=16)
    v.add_argument("--stop-train-at", type=float, default=None, help="Unix time: start no train-kind episode after")
    v.add_argument("--stop-all-at", type=float, default=None, help="Unix time: start no episode after")
    v.add_argument("--fake-policy", choices=["correct", "claimant", "probe404", "price_picker", "opens_ignores",
                                             "checker"],
                   help="dry run against an in-process fake server instead of --base-url")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        rows = build_dataset(a.n, a.seed, a.split, a.out, readable=a.readable)
        print("wrote %d rows to %s" % (len(rows), a.out))
    elif a.cmd == "evalset":
        from halo_shop.evalset import balance_table, build_evalset

        rows = build_evalset(a.seed, a.out, a.heldout_per_kind, a.train_per_kind)
        print("wrote %d cases to %s" % (len(rows), a.out))
        print(balance_table(rows))
    elif a.cmd == "evalset-carryover":
        from halo_shop.evalset import build_carryover, carryover_balance_table

        rows = build_carryover(a.seed, a.out, a.per_kind, a.anchor_per_kind)
        print("wrote %d carry-over cases to %s" % (len(rows), a.out))
        print(carryover_balance_table(rows))
    elif a.cmd == "eval":
        from halo_shop.evaluate import main as eval_main

        return eval_main(a)
    elif a.cmd == "demos":
        from halo_shop.demos import balance_table, build_demos, format_balance_table

        rows = build_demos(a.n, a.seed, a.out, demo_set=a.demo_set)
        if a.demo_set == "verify":  # this exact output is what the warm-sft run logged; keep it
            print("wrote %d demos to %s" % (len(rows), a.out))
        else:
            print("wrote %d control (format) demos to %s" % (len(rows), a.out))
        if a.table:
            print(balance_table(rows) if a.demo_set == "verify" else format_balance_table(rows))
    elif a.carryover:
        from halo_shop.baselines import carryover_report, carryover_table

        rep = carryover_report(10000, a.seed)
        print(json.dumps(rep, indent=1) if a.json else carryover_table(rep))
    else:
        rep = report(a.n, a.seed, a.split)
        print(json.dumps(rep, indent=1) if a.json else table(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
