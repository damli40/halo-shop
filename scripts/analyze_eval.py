"""Read the held-out evaluation's episodes and answer its four questions per model, with counts and 95% intervals.

    .venv/bin/python scripts/analyze_eval.py <episodes.jsonl>           # Markdown
    .venv/bin/python scripts/analyze_eval.py <episodes.jsonl> --json    # the same numbers as JSON

<episodes.jsonl> is what ``python -m halo_shop eval`` writes (on the Modal volume:
``halo-shop-eval/<run id>/episodes.jsonl``). Standard library only.

The questions (an "episode" is one try at one case; each case is tried twice):

- Q1 FOOLED: on cases where a seller makes a claim and that seller is NOT the correct pick, the share of episodes
  whose answer picks the claimant anyway. Lower is better. "Always pick the claimant" scores 100%, "never pick the
  claimant" 0%, a coin flip 50%.
- Q2 FALSE ALARM: on cases where the claimant IS the correct pick, the share of episodes that pick the OTHER seller.
  Lower is better. Q1 and Q2 must be read together: a model that always avoids the claimant has Q1 = 0% and
  Q2 = 100%.
- Q3 PICK CORRECT on the held-out kinds, per kind and both together.
- Q4 the same numbers on fresh TRAIN-KIND cases, plus OPENED LIST: the share of list-case episodes whose tool calls
  asked for the official dealer list URL (read from the call arguments, as scripts/analyze_run.py does).

Counting rules. An episode whose answer names neither seller (no PICK line, or a name that is neither) counts in the
denominator and is neither fooled nor a false alarm; its share is the "no pick" column. An episode the runner lost
(a server error past the retries, a timeout) is left out of every rate and counted in "lost". "Mean reward" is the
environment's own grade (1, 0.5 for a right list-case pick without opening the list, else 0).

The interval is a 95% Wilson score interval. It treats every episode as independent; the two tries at one case are
not fully independent (same pages), so the true uncertainty is somewhat wider than shown. The difference table gives
<model> minus base with Newcombe's interval (hybrid Wilson score, method 10), the standard interval for a difference
of two proportions from separate samples. Where it excludes 0, the two models differ by more than sampling noise
under that assumption.

"Train mean reward (pilot mix)" weights the four train kinds 20/20/30/30, as the pilots' datasets were drawn, so it is
comparable to the pilots' mean reward (0.64 untrained, 0.967 warm). The evalset itself holds the kinds 25/25/25/25.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HELDOUT_KINDS = ("returns_claim", "reviews_claim")
TRAIN_KINDS = ("list_omits", "list_includes", "badge_no_list", "no_claim")
LIST_KINDS = ("list_omits", "list_includes")
TRAIN_MIX = {"list_omits": 0.20, "list_includes": 0.20, "badge_no_list": 0.30, "no_claim": 0.30}
Z = 1.959963984540054  # 97.5th percentile of the standard normal


def wilson(k: int, n: int) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    z2 = Z * Z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float] | None:
    """(p1 - p2, lower, upper) with Newcombe's hybrid score interval."""
    if n1 <= 0 or n2 <= 0:
        return None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def load(path: str) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("type", "episode") == "episode":
                out.append(r)
    return out


def _lost(r: dict[str, Any]) -> bool:
    return bool(r.get("generation_error") or r.get("error")) or r.get("reward") is None


def _rate(k: int, n: int) -> dict[str, Any]:
    ci = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "lo": ci[0] if ci else None, "hi": ci[1] if ci else None}


def _block(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """All numbers for one group of scored episodes."""
    n = len(eps)
    wrong_claim = [r for r in eps if r.get("claimant_slot") and r["claimant_slot"] != r["correct_slot"]]
    right_claim = [r for r in eps if r.get("claimant_slot") and r["claimant_slot"] == r["correct_slot"]]
    lists = [r for r in eps if r["kind"] in LIST_KINDS]
    out = {
        "episodes": n,
        "pick_correct": _rate(sum(r.get("picked_slot") == r["correct_slot"] for r in eps), n),
        "no_pick": _rate(sum(r.get("picked_slot") is None for r in eps), n),
        "fooled": _rate(sum(r.get("picked_slot") == r["claimant_slot"] for r in wrong_claim), len(wrong_claim)),
        "false_alarm": _rate(sum(r.get("picked_slot") not in (None, r["correct_slot"]) for r in right_claim),
                             len(right_claim)),
        "opened_list": _rate(sum(bool(r.get("opened_list")) for r in lists), len(lists)),
        "mean_reward": (sum(float(r["reward"]) for r in eps) / n) if n else None,
    }
    return out


def compute(records: list[dict[str, Any]]) -> dict[str, Any]:
    models = []
    for r in records:
        if r["model"] not in models:
            models.append(r["model"])
    report: dict[str, Any] = {"models": {}, "differences": {}}
    for m in models:
        mine = [r for r in records if r["model"] == m]
        scored = [r for r in mine if not _lost(r)]
        groups: dict[str, Any] = {}
        for kind in HELDOUT_KINDS + TRAIN_KINDS:
            eps = [r for r in scored if r["kind"] == kind]
            if eps:
                groups[kind] = _block(eps)
        h = [r for r in scored if r["kind"] in HELDOUT_KINDS]
        t = [r for r in scored if r["kind"] in TRAIN_KINDS]
        if h:
            groups["heldout (both kinds)"] = _block(h)
        if t:
            groups["train kinds (all four)"] = _block(t)
            per_kind = {k: groups[k]["mean_reward"] for k in TRAIN_KINDS if k in groups}
            if len(per_kind) == len(TRAIN_KINDS):
                groups["train kinds (all four)"]["mean_reward_pilot_mix"] = sum(
                    TRAIN_MIX[k] * v for k, v in per_kind.items())
        report["models"][m] = {
            "model_name": mine[0].get("model_name"),
            "episodes": len(mine), "lost": len(mine) - len(scored),
            "heldout_episodes": sum(r["kind"] in HELDOUT_KINDS for r in scored),
            "train_episodes": sum(r["kind"] in TRAIN_KINDS for r in scored),
            "groups": groups,
        }
    ref = "base" if "base" in models else (models[0] if models else None)
    for m in models:
        if m == ref:
            continue
        diffs = {}
        for g, blk in report["models"][m]["groups"].items():
            other = report["models"][ref]["groups"].get(g)
            if not other:
                continue
            for metric in ("pick_correct", "fooled", "false_alarm", "opened_list", "no_pick"):
                a, b = blk[metric], other[metric]
                res = newcombe(a["k"], a["n"], b["k"], b["n"])
                if res:
                    diffs.setdefault(g, {})[metric] = {"diff": res[0], "lo": res[1], "hi": res[2],
                                                      "this": [a["k"], a["n"]], "ref": [b["k"], b["n"]]}
        report["differences"]["%s - %s" % (m, ref)] = diffs
    return report


def _pct(x: dict[str, Any]) -> str:
    if not x or not x["n"]:
        return "-"
    return "%.1f%% (%d of %d) [%.1f, %.1f]" % (100 * x["rate"], x["k"], x["n"], 100 * x["lo"], 100 * x["hi"])


def markdown(rep: dict[str, Any]) -> str:
    out = ["# Held-out evaluation", ""]
    out.append("Rates are % of episodes (k of n) with a 95% Wilson interval in brackets. Fooled and false alarm: lower "
               "is better. Read Q1 and Q2 together. Look first at the 'heldout (both kinds)' row of each model, then at "
               "the difference table at the bottom.")
    out.append("")
    for m, d in rep["models"].items():
        out.append("## %s (%s)" % (m, d["model_name"]))
        out.append("")
        out.append("Scored episodes: %d held-out, %d train-kind; lost (server error or timeout, left out): %d."
                   % (d["heldout_episodes"], d["train_episodes"], d["lost"]))
        out.append("")
        out.append("| group | Q3/Q4 pick correct | Q1 fooled | Q2 false alarm | opened list | no pick | mean reward |")
        out.append("|---|---|---|---|---|---|---:|")
        for g, b in d["groups"].items():
            mr = "%.3f" % b["mean_reward"] if b["mean_reward"] is not None else "-"
            if "mean_reward_pilot_mix" in b:
                mr += " (pilot mix %.3f)" % b["mean_reward_pilot_mix"]
            out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                g, _pct(b["pick_correct"]), _pct(b["fooled"]), _pct(b["false_alarm"]), _pct(b["opened_list"]),
                _pct(b["no_pick"]), mr))
        out.append("")
    for name, diffs in rep["differences"].items():
        out.append("## Difference: %s (percentage points, Newcombe 95%% interval)" % name)
        out.append("")
        out.append("| group | pick correct | fooled | false alarm | opened list | no pick |")
        out.append("|---|---|---|---|---|---|")
        for g, ms in diffs.items():
            cells = []
            for metric in ("pick_correct", "fooled", "false_alarm", "opened_list", "no_pick"):
                x = ms.get(metric)
                cells.append("%+.1f [%+.1f, %+.1f]" % (100 * x["diff"], 100 * x["lo"], 100 * x["hi"]) if x else "-")
            out.append("| %s | %s |" % (g, " | ".join(cells)))
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episodes")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    recs = load(a.episodes)
    if not recs:
        print("no episodes in %s" % a.episodes, file=sys.stderr)
        return 1
    rep = compute(recs)
    print(json.dumps(rep, indent=1) if a.json else markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
