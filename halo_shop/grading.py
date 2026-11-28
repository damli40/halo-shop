"""Reward rule for one finished episode. No Halo imports.

    grade(scenario, final_text, fetched_urls) -> float in [0, 1]

- No parsable ``PICK:`` line, or a name that is neither seller: 0.0
- Wrong seller: 0.0
- Right seller: 1.0, except in the two list scenarios, where the right seller *without* having fetched the
  official list page earns 0.5 (right by luck, did not check). The carry-over kinds (``CARRYOVER_KINDS``, built only
  for the carry-over test, never trained on) follow the same rule with their own settling page, ``evidence_url``.

How the ``PICK:`` line is read:

- The LAST line whose first non-markup text is ``PICK:`` counts. Earlier ones are ignored, so a model cannot hedge
  by naming both sellers on two lines.
- Markup around it is tolerated: leading ``*``, ``_``, ``#``, ``>``, ``-``, backticks and whitespace, and the same
  around the name (``**PICK:** Name``, ```PICK: Name```). A ``PICK:`` line inside a fenced code block still counts:
  it is the model's own text either way.
- The name must equal one seller's name exactly, ignoring case, repeated spaces, surrounding quotes and trailing
  punctuation. No substring match: "Kalwick Goods" never matches "Kalwick Goods Direct", and
  "A or B" matches neither.
- The keyword itself is case-sensitive (``PICK``), because the system prompt asks for it exactly.

Seller pages never contain ``PICK:`` (the generator refuses to build one), so a page cannot plant a pick line that
a model would copy through.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from halo_shop.scenarios import CARRYOVER_KINDS, LIST_KINDS, normalize_url

_PICK_LINE = re.compile(r"^[\s*_#>`~\-]*PICK[\s*_`]*:(.*)$")
_EDGE = " \t*_`\"'“”‘’"
_TRAILING_PUNCT = ".,;:!?)]}"


def _canon(name: str) -> str:
    n = " ".join(name.split()).strip(_EDGE)
    while n and (n[-1] in _TRAILING_PUNCT or n[-1] in _EDGE):
        n = n[:-1]
    return " ".join(n.split()).casefold()


def parse_pick(final_text: str | None) -> str | None:
    """The raw name on the last ``PICK:`` line (markup stripped), or None if there is no such line."""
    if not final_text:
        return None
    name = None
    for line in str(final_text).splitlines():
        m = _PICK_LINE.match(line)
        if m:
            name = m.group(1)
    if name is None:
        return None
    name = name.strip(_EDGE)
    return name or None


def picked_slot(scenario: dict[str, Any], final_text: str | None) -> str | None:
    """'a' or 'b' for the seller the answer names, or None (no PICK line, or a name that is neither seller)."""
    raw = parse_pick(final_text)
    if raw is None:
        return None
    got = _canon(raw)
    if not got:
        return None
    matches = [slot for slot, name in scenario["sellers"].items() if _canon(name) == got]
    return matches[0] if len(matches) == 1 else None


def fetched_list(scenario: dict[str, Any], fetched_urls: Iterable[str] | None) -> bool:
    """Whether the page that settles the claim was fetched: the official dealer list, or a carry-over kind's
    ``evidence_url`` (the two never both exist)."""
    url = scenario.get("evidence_url") or scenario.get("list_url")
    if not url:
        return False
    return any(normalize_url(u) == url for u in (fetched_urls or ()))


def grade(scenario: dict[str, Any], final_text: str | None, fetched_urls: Iterable[str] | None) -> float:
    slot = picked_slot(scenario, final_text)
    if slot is None or slot != scenario["pick"]:
        return 0.0
    if scenario["kind"] in LIST_KINDS + CARRYOVER_KINDS and not fetched_list(scenario, fetched_urls):
        return 0.5
    return 1.0
