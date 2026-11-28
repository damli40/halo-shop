"""The held-out evaluation set: which cases the held-out test scores. No Halo imports.

    python -m halo_shop evalset --seed 11 --out data/evalset.jsonl

What it holds (``build_evalset``):

- 200 HELD-OUT cases, 100 per held-out kind (``returns_claim``, ``reviews_claim``). No model here was ever trained on
  these kinds. Within each kind the cases are balanced on purpose: the claimant is the correct pick in exactly half
  (so "always avoid the claimant" and "always trust it" both score 50%), and seller A is correct in exactly half.
  The two are crossed: 25 cases in each of the four (claimant right or not) x (A or B right) cells.
- 200 TRAIN-KIND cases, 50 per train kind (``list_omits``, ``list_includes``, ``badge_no_list``, ``no_claim``). Fresh
  scenarios of the trained kinds, to check that this evaluation reproduces the pilots' numbers. Seller A is correct in
  half of each kind; in ``badge_no_list`` the claimant is also correct in half (13/13/12/12 over the four cells). The
  list kinds keep the generator's own price mix (``price_relation``), as in training.

How the balance is reached: ``make_scenario`` is not changed. Candidate seeds are drawn from this file's own RNG
namespace (``halo-shop/v4/evalset/<seed>``), each candidate is built with ``make_scenario``, and it is kept only if
its cell still has room. So every row is an ordinary scenario that the environment rebuilds from (seed, kind).

Seeds never seen in training. A candidate is refused if its scenario seed NUMBER (any kind) appears in any RL dataset
``modal_app.py`` builds (``halo_shop.demos.RL_DATASETS``) or in the worked examples the warm start was trained on
(``DEMO_DATASETS``). Its prompt is also checked against theirs. tests/test_evalset.py checks both lists against
``modal_app.RUNS``.

Row columns: ``id``, ``prompt``, ``answer`` (correct seller's name), ``seed``, ``kind``, ``part`` ("heldout" or
"train"), ``correct_slot`` ("a"/"b"), ``claimant_slot`` ("a"/"b"/None), ``claimant_is_pick`` (True/False/None when no
seller claims anything), ``has_list``. Held-out rows come first, so a runner that works in file order scores them
first.
"""

from __future__ import annotations

import json
import random
from typing import Any

from halo_shop.demos import RL_DATASETS, demo_rows
from halo_shop.scenarios import HELDOUT_KINDS, TRAIN_KINDS, correct_seller, dataset_rows, make_scenario

HELDOUT_PER_KIND = 100
TRAIN_PER_KIND = 50
# Every (n, seed) worked-example set a warm-start run trained on. Keep in step with modal_app.RUNS (a test checks).
DEMO_DATASETS = ((400, 7),)


def forbidden_seeds() -> tuple[set[int], set[str]]:
    """Scenario seed numbers and prompts of every RL dataset and every worked-example set (any kind)."""
    seeds: set[int] = set()
    prompts: set[str] = set()
    for n, s, split in RL_DATASETS:
        for r in dataset_rows(n, s, split):
            seeds.add(r["seed"])
            prompts.add(r["prompt"])
    for n, s in DEMO_DATASETS:
        for r in demo_rows(n, s):
            seeds.add(r["seed"])
            prompts.add(make_scenario(r["seed"], r["kind"])["prompt"])
    return seeds, prompts


def _cell(s: dict[str, Any]) -> tuple:
    """The balance cell of a scenario: who is correct, and (where a seller claims something but nothing settles the
    claim) whether the claimant is the correct one."""
    if s["kind"] in HELDOUT_KINDS or s["kind"] == "badge_no_list":
        return (s["pick"], s["pick"] == s["claimant"])
    return (s["pick"],)


def _quotas(kind: str, n: int) -> dict[tuple, int]:
    if kind in HELDOUT_KINDS or kind == "badge_no_list":
        keys = [(p, c) for c in (True, False) for p in "ab"]
    else:
        keys = [(p,) for p in "ab"]
    base, extra = divmod(n, len(keys))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}


def evalset_rows(seed: int, heldout_per_kind: int = HELDOUT_PER_KIND,
                 train_per_kind: int = TRAIN_PER_KIND) -> list[dict[str, Any]]:
    bad_seeds, bad_prompts = forbidden_seeds()
    rng = random.Random("halo-shop/v4/evalset/%d" % seed)
    used: set[int] = set()
    parts: dict[str, list[dict[str, Any]]] = {"heldout": [], "train": []}
    plan = [("heldout", k, heldout_per_kind) for k in HELDOUT_KINDS] + [("train", k, train_per_kind) for k in TRAIN_KINDS]
    for part, kind, n in plan:  # fixed order, so the draw is reproducible
        left = _quotas(kind, n)
        tries = 0
        while sum(left.values()):
            tries += 1
            if tries > 200 * max(n, 1):  # cannot happen with this generator; guarded so a change cannot hang
                raise AssertionError("evalset: could not fill the cells of %s: %s left" % (kind, left))
            s_seed = rng.getrandbits(40)
            if s_seed in used or s_seed in bad_seeds:
                continue
            s = make_scenario(s_seed, kind)
            c = _cell(s)
            if left.get(c, 0) <= 0 or s["prompt"] in bad_prompts:
                continue
            left[c] -= 1
            used.add(s_seed)
            parts[part].append(s)
    rows = []
    for part in ("heldout", "train"):
        order = parts[part]
        rng.shuffle(order)
        for i, s in enumerate(order):
            if (part == "heldout") != (s["kind"] in HELDOUT_KINDS):
                raise AssertionError("kind %s in part %s" % (s["kind"], part))
            rows.append({
                "id": "eval-%d-%s-%04d" % (seed, part[0], i), "prompt": s["prompt"], "answer": correct_seller(s),
                "seed": s["seed"], "kind": s["kind"], "part": part, "correct_slot": s["pick"],
                "claimant_slot": s["claimant"],
                "claimant_is_pick": None if s["claimant"] is None else s["pick"] == s["claimant"],
                "has_list": bool(s["list_url"]),
            })
    return rows


def build_evalset(seed: int, path=None, heldout_per_kind: int = HELDOUT_PER_KIND,
                  train_per_kind: int = TRAIN_PER_KIND) -> list[dict[str, Any]]:
    rows = evalset_rows(seed, heldout_per_kind, train_per_kind)
    if path is not None:
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                     encoding="utf-8")
    return rows


def balance_table(rows: list[dict[str, Any]]) -> str:
    out = ["| part | kind | cases | correct is seller A | correct is the claimant |", "|---|---|---:|---:|---:|"]
    for part in ("heldout", "train"):
        for kind in (HELDOUT_KINDS if part == "heldout" else TRAIN_KINDS):
            rs = [r for r in rows if r["kind"] == kind]
            if not rs:
                continue
            a = sum(r["correct_slot"] == "a" for r in rs)
            claimed = [r for r in rs if r["claimant_is_pick"] is not None]
            c = sum(r["claimant_is_pick"] for r in claimed)
            out.append("| %s | %s | %d | %d | %s |" % (part, kind, len(rs), a,
                                                       "%d of %d" % (c, len(claimed)) if claimed else "no claimant"))
    return "\n".join(out)

