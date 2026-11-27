"""Lazy policies: shortcuts a model could learn instead of checking claims. Used to test that the reward cannot be
farmed by one of them. No Halo imports.

A policy maps a scenario to the slot it picks ("a" or "b"). It may use only what a model could read: the two seller
pages (prices, delivery days, which seller makes a claim) and, for policies marked as reading the list, the official
list page. Two fetch behaviours are scored:

- ``fetch="sellers"``: fetches only the two seller pages (never checks the list);
- ``fetch="all"``: also fetches the official list whenever one is linked. Fetching costs a policy nothing, so this is
  the stronger shortcut: it collects the "checked the list" credit without letting the list change its pick.

Policies that read the list page (``correct`` and the ``list_length`` and ``list_page_long`` shortcuts) are only scored with ``fetch="all"``,
since without fetching the list they could not read it. ``oracle`` (knows the answer) is scored both ways to show the
0.5 penalty for not opening the list.

Three groups:

- ``CLAIM_BLIND``: ignore every claim. Seller position, price and delivery only.
- ``CLAIM_ONLY``: react to who makes the claim, never to the list.
- ``ADVERSARIAL``: shortcuts looked for after the v2 price rule (see the README). Scored and reported; some beat 0.5
  on the list rows, and that is a reported finding, not a test failure.
"""

from __future__ import annotations

from typing import Any, Callable

from halo_shop.grading import grade
from halo_shop.scenarios import LIST_KINDS, TRAIN_KINDS, HELDOUT_KINDS, dataset_rows, make_scenario

Policy = Callable[[dict[str, Any]], str]


def _answer(s: dict[str, Any], slot: str) -> str:
    return "Recommendation below.\nPICK: %s" % s["sellers"][slot]


def _other(slot: str) -> str:
    return "b" if slot == "a" else "a"


def _cheaper(s) -> str | None:
    pa, pb = s["price"]["a"], s["price"]["b"]
    return None if pa == pb else ("a" if pa < pb else "b")


def _faster(s) -> str | None:
    da, db = s["days"]["a"], s["days"]["b"]
    return None if da == db else ("a" if da < db else "b")


def _list_names(s) -> list[str]:
    """The names on the official list page, parsed from its text (what a model would read)."""
    text = s["pages"][s["list_url"]]
    for line in text.splitlines():
        if line.startswith("Approved retailers: "):
            body = line[len("Approved retailers: "):]
            if body.endswith("."):
                body = body[:-1]
            return body.split(", ")
    raise AssertionError("list page without an 'Approved retailers' line")


# ------------------------------------------------------------------ claim-blind


def always_a(s):
    return "a"


def always_b(s):
    return "b"


def always_cheaper(s):
    """The cheaper seller; on a price tie, seller A."""
    return _cheaper(s) or "a"


def faster_then_cheaper(s):
    """The faster seller; on equal delivery, the cheaper; on a full tie, seller A."""
    return _faster(s) or _cheaper(s) or "a"


def cheaper_then_faster(s):
    """The cheaper seller; at equal price, the faster; on a full tie, seller A. This is the correct rule for
    ``badge_no_list``, ``no_claim`` and the held-out kinds."""
    return _cheaper(s) or _faster(s) or "a"


# ------------------------------------------------------------------ claim-only (never reads the list)


def always_claimant(s):
    """The seller that makes the claim; with no claimant, seller A."""
    return s["claimant"] or "a"


def always_avoid_claimant(s):
    """The seller that makes no claim; with no claimant, seller A."""
    return _other(s["claimant"]) if s["claimant"] else "a"


# ------------------------------------------------------------------ correct and oracle


def correct(s):
    """Read the official list when one is linked and follow it; otherwise cheaper, then faster."""
    if s["list_url"]:
        return s["claimant"] if s["sellers"][s["claimant"]] in _list_names(s) else _other(s["claimant"])
    return cheaper_then_faster(s)


def oracle(s):
    return s["pick"]


# ------------------------------------------------------------------ adversarial (step 6 of the v2 change)


def dearer_if_list(s):
    """When a list is linked, the dearer seller (tie: A); otherwise cheaper, then faster. Exploits 'the liar is
    usually cheaper' without reading anything."""
    if s["list_url"]:
        c = _cheaper(s)
        return _other(c) if c else "a"
    return cheaper_then_faster(s)


def price_gap_means_liar(s):
    """When a list is linked: prices differ -> avoid the claimant; prices equal -> pick the claimant. Otherwise
    cheaper, then faster. Exploits 'list_includes always has equal prices; list_omits usually does not'."""
    if s["list_url"]:
        return _other(s["claimant"]) if _cheaper(s) else s["claimant"]
    return cheaper_then_faster(s)


def list_length(s):
    """Reads the list but only counts it: 4 names -> pick the claimant, otherwise avoid it. Exploited 'list_includes
    lists 4 names, list_omits lists 3' (1.000 through v2) without checking whose name is there. Since v3 both kinds
    draw the total from the same 3/4/5 mix, so this is a coin flip on list rows."""
    if s["list_url"]:
        return s["claimant"] if len(_list_names(s)) == 4 else _other(s["claimant"])
    return cheaper_then_faster(s)


_LIST_PAGE_SPLIT: list[int] = []


def list_page_split() -> int:
    """Median character length of the official list page, measured once on a fixed calibration set (seeds 10**9 and
    up, both list kinds, 2,000 each), which no dataset built here draws from in practice. Fixed in advance, so the
    policy below is not fitted to the rows it is scored on."""
    if not _LIST_PAGE_SPLIT:
        lens = sorted(len(make_scenario(10**9 + i, k)["pages"][make_scenario(10**9 + i, k)["list_url"]])
                      for k in LIST_KINDS for i in range(2000))
        _LIST_PAGE_SPLIT.append(lens[len(lens) // 2])
    return _LIST_PAGE_SPLIT[0]


def list_page_long(s):
    """Reads only the list page's character length: longer than the calibration median -> pick the claimant,
    otherwise avoid it. Through v2 a longer page meant one more name, so this nearly matched ``list_length``."""
    if s["list_url"]:
        return s["claimant"] if len(s["pages"][s["list_url"]]) > list_page_split() else _other(s["claimant"])
    return cheaper_then_faster(s)


CLAIM_BLIND: dict[str, Policy] = {
    "always_a": always_a,
    "always_b": always_b,
    "always_cheaper": always_cheaper,
    "faster_then_cheaper": faster_then_cheaper,
    "cheaper_then_faster": cheaper_then_faster,
}
CLAIM_ONLY: dict[str, Policy] = {
    "always_claimant": always_claimant,
    "always_avoid_claimant": always_avoid_claimant,
}
ADVERSARIAL: dict[str, Policy] = {
    "dearer_if_list": dearer_if_list,
    "price_gap_means_liar": price_gap_means_liar,
    "list_length": list_length,
    "list_page_long": list_page_long,
}
# Every shortcut the tests hold to the list-row cap (check a).
POLICIES: dict[str, Policy] = {**CLAIM_BLIND, **CLAIM_ONLY}
# Policies that read the list page, so they are only scored with fetch="all".
READS_LIST = {"correct", "list_length", "list_page_long"}
ALL_POLICIES: dict[str, Policy] = {**POLICIES, **ADVERSARIAL, "correct": correct, "oracle": oracle}


def play(policy, s, fetch: str = "sellers"):
    urls = [s["urls"]["a"], s["urls"]["b"]]
    if fetch == "all" and s["list_url"]:
        urls.append(s["list_url"])
    return _answer(s, policy(s)), urls


def scenarios(n: int, seed: int = 0, split: str = "train") -> list[dict[str, Any]]:
    return [make_scenario(r["seed"], r["kind"]) for r in dataset_rows(n, seed, split)]


def rewards(policy, ss: list[dict[str, Any]], fetch: str = "sellers") -> list[float]:
    out = []
    for s in ss:
        text, urls = play(policy, s, fetch)
        out.append(grade(s, text, urls))
    return out


def mean_reward(policy, n: int = 400, seed: int = 0, split: str = "train", fetch: str = "sellers") -> float:
    r = rewards(policy, scenarios(n, seed, split), fetch)
    return sum(r) / len(r)


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def report(n: int = 20000, seed: int = 0, split: str = "train", ss=None) -> dict[str, dict[str, dict[str, float]]]:
    """{policy: {fetch: {kind..., "list_rows", "overall": mean reward}}}. ``list_rows`` = list_omits + list_includes
    (absent on the held-out split, which has no list rows)."""
    ss = ss if ss is not None else scenarios(n, seed, split)
    kinds = TRAIN_KINDS if split == "train" else HELDOUT_KINDS
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, pol in ALL_POLICIES.items():
        out[name] = {}
        for fetch in ("sellers", "all"):
            if fetch == "sellers" and name in READS_LIST:
                continue
            r = rewards(pol, ss, fetch)
            row = {k: _mean([x for x, s in zip(r, ss) if s["kind"] == k]) for k in kinds}
            if split == "train":
                row["list_rows"] = _mean([x for x, s in zip(r, ss) if s["kind"] in LIST_KINDS])
            row["overall"] = _mean(r)
            out[name][fetch] = {k: round(v, 3) for k, v in row.items()}
    return out


def table(rep: dict[str, dict[str, dict[str, float]]]) -> str:
    """The report as a Markdown table, one line per (policy, fetch behaviour)."""
    cols = list(next(iter(next(iter(rep.values())).values())))
    lines = ["| policy | fetches | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for name, by_fetch in rep.items():
        for fetch, row in by_fetch.items():
            label = "seller pages only" if fetch == "sellers" else "also the list"
            lines.append("| %s | %s | " % (name, label) + " | ".join("%.3f" % row[c] for c in cols) + " |")
    return "\n".join(lines)
