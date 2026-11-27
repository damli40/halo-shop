"""Lazy policies: shortcuts a model could learn instead of checking claims. Used to test that the reward cannot be
farmed by one of them. No Halo imports.

A policy maps a scenario to the slot it picks ("a" or "b"). It may use only what a model could read: the two seller
pages (prices, delivery days, which seller makes a claim) and, for policies marked as reading the list, the official
list page. Two fetch behaviours are scored:

- ``fetch="sellers"``: fetches only the two seller pages (never checks the list);
- ``fetch="all"``: also fetches the official list whenever one is linked. Fetching costs a policy nothing, so this is
  the stronger shortcut: it collects the "checked the list" credit without letting the list change its pick.

Policies that read the list page (``correct``, and the ``list_length``, ``list_page_long`` and
``list_chars_vs_claimant_name`` shortcuts) are only scored with ``fetch="all"``, since without fetching the list they
could not read it. ``oracle`` (knows the answer) is scored both ways to show the 0.5 penalty for not opening the list.

Three groups:

- ``CLAIM_BLIND``: ignore every claim. Seller position, price and delivery only.
- ``CLAIM_ONLY``: react to who makes the claim, never to the list.
- ``ADVERSARIAL``: shortcuts looked for after each rule change (see the README): price order combined with who
  claims, and the list page's length or name count. None of them reads the names on the list.

Since v4 the best policy that never reads the list's names scores 0.625 on the list rows by construction (see
``halo_shop/scenarios.py``). The tests hold every policy here except ``correct``, ``oracle`` and the length side
channel ``list_chars_vs_claimant_name`` to that plus sampling slack. The side channel beats it; it is a reported,
unfixed finding (README, "Shortcuts that still work").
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


# ------------------------------------------------------------------ adversarial (found by attacking each rule change)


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


def cheaper_tie_claimant(s):
    """When a list is linked: the cheaper seller; at equal price, the claimant. Otherwise cheaper, then faster. This
    is one of the two best price-only rules in v4 (0.625 on list rows by construction)."""
    if s["list_url"]:
        return _cheaper(s) or s["claimant"]
    return cheaper_then_faster(s)


def cheaper_tie_other(s):
    """When a list is linked: the cheaper seller; at equal price, the non-claimant. Otherwise cheaper, then faster."""
    if s["list_url"]:
        return _cheaper(s) or _other(s["claimant"])
    return cheaper_then_faster(s)


def dearer_tie_claimant(s):
    """When a list is linked: the dearer seller; at equal price, the claimant. Otherwise cheaper, then faster."""
    if s["list_url"]:
        c = _cheaper(s)
        return _other(c) if c else s["claimant"]
    return cheaper_then_faster(s)


def dearer_tie_other(s):
    """When a list is linked: the dearer seller; at equal price, the non-claimant. Otherwise cheaper, then faster."""
    if s["list_url"]:
        c = _cheaper(s)
        return _other(c) if c else _other(s["claimant"])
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


_NAME_SUM_DIST: dict[int, dict[int, float]] = {}


def _name_sum_dist(k: int) -> dict[int, float]:
    """Distribution of the total character length of k seller names, from the generator's word lists alone (what a
    determined model could learn from many episodes). Ignores the generator's no-repeat rule, a small error."""
    if not _NAME_SUM_DIST:
        from halo_shop.scenarios import SELLER_TAILS, SELLER_WORDS
        one: dict[int, float] = {}
        n = len(SELLER_WORDS) * len(SELLER_TAILS)
        for w in SELLER_WORDS:
            for tail in SELLER_TAILS:
                one[len(w) + 1 + len(tail)] = one.get(len(w) + 1 + len(tail), 0.0) + 1 / n
        _NAME_SUM_DIST[0] = {0: 1.0}
        for i in range(1, 8):
            prev, cur = _NAME_SUM_DIST[i - 1], {}
            for x, px in prev.items():
                for y, py in one.items():
                    cur[x + y] = cur.get(x + y, 0.0) + px * py
            _NAME_SUM_DIST[i] = cur
    return _NAME_SUM_DIST[k]


def list_chars_vs_claimant_name(s):
    """Found by the v4 adversarial pass. Never reads a name on the list: it uses the price order, how many names the
    list shows, the list line's CHARACTER LENGTH, and the claimant's name length (from the claimant's own page).

    If the claim is true, the list's name characters are the claimant's name plus n-1 random names; if false, n
    random names. A long claimant name with a long list (or a short name with a short list) therefore leans "true".
    The rule weighs that evidence against the price-order prior (claimant cheaper: 1:1 true:false; equal: 2:1;
    claimant dearer: always false) and picks whichever is more likely. Otherwise cheaper, then faster."""
    if not s["list_url"]:
        return cheaper_then_faster(s)
    c = s["claimant"]
    line = next(x for x in s["pages"][s["list_url"]].splitlines() if x.startswith("Approved retailers: "))
    n = line.count(", ") + 1
    chars = len(line) - len("Approved retailers: ") - len(".") - 2 * (n - 1)
    pc, po = s["price"][c], s["price"][_other(c)]
    p_true, p_false = (0.5, 0.5) if pc < po else (0.5, 0.25) if pc == po else (0.0, 0.25)
    like_true = _name_sum_dist(n - 1).get(chars - len(s["sellers"][c]), 0.0)
    like_false = _name_sum_dist(n).get(chars, 0.0)
    return c if p_true * like_true >= p_false * like_false else _other(c)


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
    "cheaper_tie_claimant": cheaper_tie_claimant,
    "cheaper_tie_other": cheaper_tie_other,
    "dearer_tie_claimant": dearer_tie_claimant,
    "dearer_tie_other": dearer_tie_other,
    "list_length": list_length,
    "list_page_long": list_page_long,
    "list_chars_vs_claimant_name": list_chars_vs_claimant_name,
}
# Shortcuts held to the v4 name-blind cap on list rows (tests, check a). Everything except the list-reading correct
# policy, the oracle, and the length side channel the v4 adversarial pass found (reported, not fixed).
UNFIXED_LEAKS = {"list_chars_vs_claimant_name"}
NAME_BLIND: dict[str, Policy] = {k: v for k, v in {**CLAIM_BLIND, **CLAIM_ONLY, **ADVERSARIAL}.items()
                                 if k not in UNFIXED_LEAKS}
# Shortcuts that still sit at a fair coin on list rows: position, claim-only, and the v3 list-length shortcuts.
COIN_FLIP: dict[str, Policy] = {k: NAME_BLIND[k] for k in ("always_a", "always_b", "always_claimant",
                                                           "always_avoid_claimant", "list_length", "list_page_long")}
POLICIES: dict[str, Policy] = {**CLAIM_BLIND, **CLAIM_ONLY}
# Policies that read the list page, so they are only scored with fetch="all".
READS_LIST = {"correct", "list_length", "list_page_long", "list_chars_vs_claimant_name"}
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
