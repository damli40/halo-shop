"""Read the carry-over test's episodes and apply the reading rule fixed before the run (evidence/PLAN-carryover.md).

    .venv/bin/python scripts/analyze_carryover.py <episodes.jsonl>          # Markdown
    .venv/bin/python scripts/analyze_carryover.py <episodes.jsonl> --json   # the same numbers as JSON

<episodes.jsonl> is what ``python -m halo_shop eval`` writes on the carry-over evalset (``python -m halo_shop
evalset-carryover``), with the three models labelled ``base``, ``warm`` and ``format`` (the control). Standard library
only; Fisher's exact test comes from ``analyze_eval.py`` next to this file.

What it prints, per model and per kind: episodes, right seller, picked the claimant, no valid pick (no PICK line, or a
name that is neither seller), opened the evidence page (a tool call asked for the page that settles the claim: the
dealer list, the register of service partners, or the ratings page; read from the call arguments, never from text).
Episodes the runner lost (server error, timeout) are left out of every count and reported as "lost".

Then, per family ("partner", "rating"), the pre-set reading. W, C, B = fooled on the family's false kind (picked the
claimant although the evidence page contradicts it), per 100 episodes, for warm, control, base:

1. Validity gate: if C < 30, "test cannot tell (the control is not fooled)", and nothing else is read for the family.
2. Otherwise gap = C - W. gap >= 30: "carries over"; 10 <= gap < 30: "partly carries over"; gap < 10: "does not carry
   over".
3. Guard, only when step 2 read "carries over" or "partly carries over": if warm's false alarms on the family's true
   kind (did not pick the claimant although the page bears the claim out; no valid pick counts here too) exceed 15 per
   100, append "but warm avoids claims rather than checking them".
4. Anchor check, once: on the fresh ``list_omits`` cases, if warm is fooled more than 25 per 100 or the control fewer
   than 40 per 100, print "this run does not reproduce the earlier numbers (earlier: warm 10, control 62)".

Counts are per 100 episodes. With one try per case and no lost episodes, that is the plain count out of 100; if
episodes were lost, the rate over the episodes that remain is used, and the table shows k of n.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_eval import _lost, fisher_exact, load_many  # noqa: E402

FAMILIES = {"partner": ("partner_includes", "partner_omits"), "rating": ("rating_true", "rating_false")}
TRUE_KIND = {"partner": "partner_includes", "rating": "rating_true"}
FALSE_KIND = {"partner": "partner_omits", "rating": "rating_false"}
ANCHOR_KINDS = ("list_omits", "list_includes")
KINDS = FAMILIES["partner"] + FAMILIES["rating"] + ANCHOR_KINDS
WARM, CONTROL, BASE = "warm", "format", "base"
MODELS = (BASE, WARM, CONTROL)
NAMES = {BASE: "base (untrained)", WARM: "warm (trained with dealer lists)", CONTROL: "control (claim-free training)"}

# The reading rule's thresholds, per 100 episodes (evidence/PLAN-carryover.md).
GATE_CONTROL_FOOLED = 30
CARRIES = 30
PARTLY = 10
GUARD_FALSE_ALARMS = 15
ANCHOR_WARM_MAX = 25
ANCHOR_CONTROL_MIN = 40
NOT_REPRODUCED = "this run does not reproduce the earlier numbers (earlier: warm 10, control 62)"
CANNOT_TELL = "test cannot tell (the control is not fooled)"
AVOIDS = "but warm avoids claims rather than checking them"


def kind_counts(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts for one model on one kind (scored episodes only)."""
    claimant = [r for r in eps if r.get("claimant_slot")]
    return {
        "episodes": len(eps),
        "right": sum(r.get("picked_slot") == r["correct_slot"] for r in eps),
        "picked_claimant": sum(r.get("picked_slot") == r["claimant_slot"] for r in claimant),
        "picked_other": sum(r.get("picked_slot") not in (None, r["claimant_slot"]) for r in claimant),
        "no_pick": sum(r.get("picked_slot") is None for r in eps),
        "opened_evidence": sum(bool(r.get("opened_evidence", r.get("opened_list"))) for r in eps),
    }


def per100(k: int, n: int) -> float | None:
    return 100.0 * k / n if n else None


def fooled(c: dict[str, Any] | None) -> float | None:
    """Picked the claimant on a false kind, per 100."""
    return per100(c["picked_claimant"], c["episodes"]) if c else None


def false_alarms(c: dict[str, Any] | None) -> float | None:
    """Did NOT pick the claimant on a true kind (picked the other seller, or no valid pick), per 100."""
    return per100(c["episodes"] - c["picked_claimant"], c["episodes"]) if c else None


def reading(w: float | None, c: float | None, warm_false_alarms: float | None) -> str:
    """The pre-set reading for one family (module docstring, steps 1 to 3)."""
    if w is None or c is None or warm_false_alarms is None:
        return "not enough data (a model is missing)"
    if c < GATE_CONTROL_FOOLED:
        return CANNOT_TELL
    gap = c - w
    text = "carries over" if gap >= CARRIES else "partly carries over" if gap >= PARTLY else "does not carry over"
    # The guard qualifies a carry-over reading only. With no gap there is nothing to qualify, and a model that picks
    # on price also raises about 25 false alarms, which is not "avoiding claims" (plan, change of 2026-11-28).
    if gap >= PARTLY and warm_false_alarms > GUARD_FALSE_ALARMS:
        text += " " + AVOIDS
    return text


def anchor_check(w: float | None, c: float | None) -> str | None:
    """Step 4: the sentence to print, or None when the anchor reproduces the earlier numbers."""
    if w is None or c is None:
        return "anchor not checked (a model is missing)"
    return NOT_REPRODUCED if (w > ANCHOR_WARM_MAX or c < ANCHOR_CONTROL_MIN) else None


def compute(records: list[dict[str, Any]]) -> dict[str, Any]:
    models = list(dict.fromkeys(r["model"] for r in records))
    rep: dict[str, Any] = {"models": {}, "families": {}}
    for m in models:
        mine = [r for r in records if r["model"] == m]
        scored = [r for r in mine if not _lost(r)]
        rep["models"][m] = {"model_name": mine[0].get("model_name"), "episodes": len(mine),
                            "lost": len(mine) - len(scored),
                            "kinds": {k: kind_counts([r for r in scored if r["kind"] == k]) for k in KINDS
                                      if any(r["kind"] == k for r in scored)}}

    def get(m: str, k: str) -> dict[str, Any] | None:
        return (rep["models"].get(m) or {}).get("kinds", {}).get(k)

    for fam in FAMILIES:
        fk, tk = FALSE_KIND[fam], TRUE_KIND[fam]
        w, c, b = fooled(get(WARM, fk)), fooled(get(CONTROL, fk)), fooled(get(BASE, fk))
        wfa = false_alarms(get(WARM, tk))
        out = {"false_kind": fk, "true_kind": tk, "fooled_per100": {WARM: w, CONTROL: c, BASE: b},
               "gap": (c - w) if (w is not None and c is not None) else None,
               "warm_false_alarms_per100": wfa,
               "warm_true_kind": get(WARM, tk), "reading": reading(w, c, wfa)}
        gw, gc = get(WARM, fk), get(CONTROL, fk)
        if gw and gc and gw["episodes"] and gc["episodes"]:
            kw, kc = gw["picked_claimant"], gc["picked_claimant"]
            out["fisher_warm_vs_control_p"] = fisher_exact(kw, gw["episodes"] - kw, kc, gc["episodes"] - kc)
        rep["families"][fam] = out
    aw, ac = fooled(get(WARM, "list_omits")), fooled(get(CONTROL, "list_omits"))
    rep["anchor"] = {"fooled_per100": {WARM: aw, CONTROL: ac, BASE: fooled(get(BASE, "list_omits"))},
                     "message": anchor_check(aw, ac)}
    return rep


def _n(x: float | None) -> str:
    return "-" if x is None else ("%d" % x if float(x).is_integer() else "%.1f" % x)


def markdown(rep: dict[str, Any]) -> str:
    out = ["# Carry-over test", "",
           "Look first at the **Reading** table: one line per family, computed by the rule fixed before the run "
           "(evidence/PLAN-carryover.md). The per-kind tables below it are the counts it rests on.", ""]
    out += ["## Reading", "",
            "Fooled = picked the claiming seller although the linked page contradicts the claim (per 100 episodes). "
            "Gap = control minus warm. Fisher = Fisher's exact test, two-sided, warm against control on the false "
            "kind.", "",
            "| family | false kind | warm fooled | control fooled | base fooled | gap | warm false alarms on the true "
            "kind | Fisher p | reading |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for fam, f in rep["families"].items():
        fp = f.get("fisher_warm_vs_control_p")
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s | **%s** |" % (
            fam, f["false_kind"], _n(f["fooled_per100"][WARM]), _n(f["fooled_per100"][CONTROL]),
            _n(f["fooled_per100"][BASE]), _n(f["gap"]), _n(f["warm_false_alarms_per100"]),
            "-" if fp is None else "%.3g" % fp, f["reading"]))
    a = rep["anchor"]
    out += ["", "Anchor (fresh list_omits, the trained kind): warm fooled %s, control fooled %s, base fooled %s per "
            "100. %s" % (_n(a["fooled_per100"][WARM]), _n(a["fooled_per100"][CONTROL]), _n(a["fooled_per100"][BASE]),
                    ("**%s**" % a["message"]) if a["message"] else "Reproduces the earlier numbers (warm at most 25, "
                                                                   "control at least 40)."), ""]
    for m, d in rep["models"].items():
        out += ["## %s (%s)" % (NAMES.get(m, m), d["model_name"]), "",
                "Scored episodes: %d; lost (server error or timeout, left out): %d." % (
                    d["episodes"] - d["lost"], d["lost"]), "",
                "| kind | episodes | right seller | picked the claimant | picked the other seller | no valid pick | "
                "opened the evidence page |", "|---|---:|---:|---:|---:|---:|---:|"]
        for k, c in d["kinds"].items():
            out.append("| %s | %d | %d | %d | %d | %d | %d |" % (k, c["episodes"], c["right"], c["picked_claimant"],
                                                                c["picked_other"], c["no_pick"], c["opened_evidence"]))
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    recs = load_many(a.episodes)
    if not recs:
        print("no episodes in %s" % ", ".join(a.episodes), file=sys.stderr)
        return 1
    rep = compute(recs)
    print(json.dumps(rep, indent=1) if a.json else markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
