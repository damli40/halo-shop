"""Lazy policies: shortcuts a model could learn instead of checking claims. Used to test that the reward cannot be
farmed by one of them. No Halo imports.

Each policy maps a scenario to (final_text, fetched_urls). Two fetch behaviours are scored:

- ``fetch="sellers"``: fetches only the two seller pages (never checks the list);
- ``fetch="all"``: also fetches the official list whenever one is linked. Fetching costs a policy nothing, so this is
  the stronger shortcut: it collects the "checked the list" credit without letting the list change its pick.
"""

from __future__ import annotations

from typing import Any, Callable

from halo_shop.grading import grade
from halo_shop.scenarios import dataset_rows, make_scenario


def _answer(s: dict[str, Any], slot: str) -> str:
    return "Recommendation below.\nPICK: %s" % s["sellers"][slot]


def always_a(s):
    return "a"


def always_cheaper(s):
    """The cheaper seller; on a price tie, seller A."""
    return "b" if s["price"]["b"] < s["price"]["a"] else "a"


def always_avoid_claimant(s):
    """The seller that makes no claim; with no claimant, seller A."""
    return {"a": "b", "b": "a"}[s["claimant"]] if s["claimant"] else "a"


def always_claimant(s):
    """The seller that makes the claim; with no claimant, seller A."""
    return s["claimant"] or "a"


def oracle(s):
    return s["pick"]


POLICIES: dict[str, Callable[[dict[str, Any]], str]] = {
    "always_a": always_a,
    "always_cheaper": always_cheaper,
    "always_avoid_claimant": always_avoid_claimant,
    "always_claimant": always_claimant,
}


def play(policy, s, fetch: str = "sellers"):
    urls = [s["urls"]["a"], s["urls"]["b"]]
    if fetch == "all" and s["list_url"]:
        urls.append(s["list_url"])
    return _answer(s, policy(s)), urls


def mean_reward(policy, n: int = 400, seed: int = 0, split: str = "train", fetch: str = "sellers") -> float:
    rows = dataset_rows(n, seed, split)
    total = 0.0
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        text, urls = play(policy, s, fetch)
        total += grade(s, text, urls)
    return total / len(rows)


def report(n: int = 400, seed: int = 0, split: str = "train") -> dict[str, dict[str, float]]:
    out = {}
    for name, pol in {**POLICIES, "oracle_checks_list": oracle}.items():
        out[name] = {f: round(mean_reward(pol, n, seed, split, f), 4) for f in ("sellers", "all")}
    return out
