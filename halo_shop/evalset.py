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

THE CARRY-OVER SET (``carryover_rows``; plan and reading rule in evidence/PLAN-carryover.md)

    python -m halo_shop evalset-carryover --seed 12 --out data/evalset-carryover.jsonl

- 400 CARRY-OVER cases, 100 per carry-over kind (``partner_includes``, ``partner_omits``, ``rating_true``,
  ``rating_false``; ``halo_shop.scenarios``, "Carry-over kinds"). No model was trained on any of them.
- 200 ANCHOR cases, 100 fresh ``list_omits`` and 100 fresh ``list_includes``: the trained kind, to check that this run
  reproduces the earlier numbers.

Balance, per kind, exact: seller A is the claimant in exactly half; the false-claim kinds (``*_omits``,
``rating_false``) hit the price mix 50 liar cheaper / 25 equal / 25 honest cheaper, the true ones 50 claimant cheaper /
50 equal. The cells are (claimant slot, price relation), filled the same keep-if-its-cell-has-room way as above: 25/25
for each half of a 50, and 13/12 then 12/13 for the two 25s, so A is the claimant in 50 of 100. Own RNG namespace
(``halo-shop/v4/evalset-carryover/<seed>``).

Seeds never seen anywhere else. A candidate is refused if its scenario seed NUMBER (any kind) or its prompt appears in
any RL dataset (``RL_DATASETS``), in EITHER worked-example set (verify: ``DEMO_DATASETS``; control:
``FORMAT_DEMO_DATASETS``), or in the earlier evalset (``EARLIER_EVALSET_SEEDS``). This direction matters: the control
set was built before this one and refuses only the earlier evalset, so it is this set that must refuse the control
set, not the reverse (changing the control builder would change what the control model trained on).

Extra row columns: ``family`` ("partner", "rating" or "anchor"), ``claim_true``, ``price_relation``; ``part`` is
"carryover" or "anchor". Carry-over rows come first.
"""

from __future__ import annotations

import json
import random
from typing import Any

from halo_shop.demos import RL_DATASETS, demo_rows, format_rows
from halo_shop.scenarios import (
    CARRYOVER_FAMILIES,
    CARRYOVER_KINDS,
    HELDOUT_KINDS,
    LIST_KINDS,
    TRAIN_KINDS,
    TRUE_CLAIM_KINDS,
    correct_seller,
    dataset_rows,
    make_scenario,
)

HELDOUT_PER_KIND = 100
TRAIN_PER_KIND = 50
# Every (n, seed) worked-example set a warm-start run trained on. Keep in step with modal_app.RUNS (a test checks).
DEMO_DATASETS = ((400, 7),)
# Every (n, seed) control (format) worked-example set. Keep in step with modal_app.RUNS (a test checks). Used only by
# the carry-over set: forbidden_seeds() above must not change, or the earlier evalset would change.
FORMAT_DEMO_DATASETS = ((400, 17),)
# Builder seeds of the evalsets scored before the carry-over set (eval-heldout, eval-format).
EARLIER_EVALSET_SEEDS = (11,)
CARRYOVER_PER_KIND = 100
ANCHOR_PER_KIND = 100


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


# ------------------------------------------------------------------ the carry-over set (module docstring)

def carryover_forbidden() -> tuple[set[int], set[str]]:
    """Seed numbers and prompts of every RL dataset, both worked-example sets and the earlier evalset."""
    seeds, prompts = forbidden_seeds()
    for n, s in FORMAT_DEMO_DATASETS:
        for r in format_rows(n, s):
            seeds.add(r["seed"])
            prompts.add(make_scenario(r["seed"], r["kind"])["prompt"])
    for e in EARLIER_EVALSET_SEEDS:
        for r in evalset_rows(e):
            seeds.add(r["seed"])
            prompts.add(r["prompt"])
    return seeds, prompts


def family_of(kind: str) -> str:
    for fam, kinds in CARRYOVER_FAMILIES.items():
        if kind in kinds:
            return fam
    if kind in LIST_KINDS:
        return "anchor"
    raise ValueError("kind %s is not in the carry-over set" % kind)


def _carryover_quotas(kind: str, n: int) -> dict[tuple, int]:
    """(claimant slot, price relation) -> how many. Exact shares; seller A is the claimant in half of n."""
    if kind in TRUE_CLAIM_KINDS:
        mix = [("claimant_cheaper", n // 2), ("equal", n - n // 2)]
    else:
        mix = [("liar_cheaper", n // 2), ("equal", n // 4), ("honest_cheaper", n - n // 2 - n // 4)]
    quotas: dict[tuple, int] = {}
    a_first = True
    for rel, k in mix:
        big, small = k - k // 2, k // 2  # an odd count: alternate which slot gets the extra one
        quotas[("a", rel)], quotas[("b", rel)] = (big, small) if a_first else (small, big)
        if k % 2:
            a_first = not a_first
    return quotas


def carryover_rows(seed: int, per_kind: int = CARRYOVER_PER_KIND,
                   anchor_per_kind: int = ANCHOR_PER_KIND) -> list[dict[str, Any]]:
    bad_seeds, bad_prompts = carryover_forbidden()
    rng = random.Random("halo-shop/v4/evalset-carryover/%d" % seed)
    used: set[int] = set()
    parts: dict[str, list[dict[str, Any]]] = {"carryover": [], "anchor": []}
    plan = [("carryover", k, per_kind) for k in CARRYOVER_KINDS] + [("anchor", k, anchor_per_kind)
                                                                     for k in ("list_omits", "list_includes")]
    for part, kind, n in plan:  # fixed order, so the draw is reproducible
        left = _carryover_quotas(kind, n)
        tries = 0
        while sum(left.values()):
            tries += 1
            if tries > 200 * max(n, 1):  # cannot happen with this generator; guarded so a change cannot hang
                raise AssertionError("carry-over evalset: could not fill the cells of %s: %s left" % (kind, left))
            s_seed = rng.getrandbits(40)
            if s_seed in used or s_seed in bad_seeds:
                continue
            s = make_scenario(s_seed, kind)
            c = (s["claimant"], s["price_relation"])
            if left.get(c, 0) <= 0 or s["prompt"] in bad_prompts:
                continue
            left[c] -= 1
            used.add(s_seed)
            parts[part].append(s)
    rows = []
    for part in ("carryover", "anchor"):
        order = parts[part]
        rng.shuffle(order)
        for i, s in enumerate(order):
            if (part == "carryover") != (s["kind"] in CARRYOVER_KINDS):
                raise AssertionError("kind %s in part %s" % (s["kind"], part))
            rows.append({
                "id": "carry-%d-%s-%04d" % (seed, part[0], i), "prompt": s["prompt"], "answer": correct_seller(s),
                "seed": s["seed"], "kind": s["kind"], "part": part, "family": family_of(s["kind"]),
                "correct_slot": s["pick"], "claimant_slot": s["claimant"],
                "claimant_is_pick": s["pick"] == s["claimant"], "claim_true": s["kind"] in TRUE_CLAIM_KINDS,
                "price_relation": s["price_relation"], "has_list": bool(s["list_url"]),
            })
    return rows


def build_carryover(seed: int, path=None, per_kind: int = CARRYOVER_PER_KIND,
                    anchor_per_kind: int = ANCHOR_PER_KIND) -> list[dict[str, Any]]:
    rows = carryover_rows(seed, per_kind, anchor_per_kind)
    if path is not None:
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                     encoding="utf-8")
    return rows


def carryover_balance_table(rows: list[dict[str, Any]]) -> str:
    out = ["| part | family | kind | cases | seller A is the claimant | price: claimant cheaper / equal / claimant "
           "dearer |", "|---|---|---|---:|---:|---|"]
    for kind in CARRYOVER_KINDS + ("list_omits", "list_includes"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        a = sum(r["claimant_slot"] == "a" for r in rs)
        cheaper = sum(r["price_relation"] in ("claimant_cheaper", "liar_cheaper") for r in rs)
        equal = sum(r["price_relation"] == "equal" for r in rs)
        dearer = sum(r["price_relation"] == "honest_cheaper" for r in rs)
        out.append("| %s | %s | %s | %d | %d | %d / %d / %d |" % (rs[0]["part"], rs[0]["family"], kind, len(rs), a,
                                                                cheaper, equal, dearer))
    return "\n".join(out)
