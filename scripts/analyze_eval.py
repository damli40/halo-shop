"""Read the held-out evaluation's episodes and answer its four questions per model, with counts and 95% intervals.

    .venv/bin/python scripts/analyze_eval.py <episodes.jsonl>           # Markdown
    .venv/bin/python scripts/analyze_eval.py <episodes.jsonl> --json    # the same numbers as JSON
    .venv/bin/python scripts/analyze_eval.py <heldout episodes> <format episodes>   # several runs side by side

<episodes.jsonl> is what ``python -m halo_shop eval`` writes (on the Modal volume:
``halo-shop-eval/<run id>/episodes.jsonl``). Several files are read as one set of models; a model label may appear in
only one file. Standard library only.

With base, warm and format all present (the control arm, README "Control arm") it also prints the difference tables
``warm - format`` and ``format - base``, Fisher's exact test (two-sided) for the fooled rate on the held-out kinds,
warm vs format (the earlier study's primary test: listing-test TEST-PLAN-VERIFY.md, "Primary 1"), and the reading
rule fixed before the run (``reading``).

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


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided p-value of Fisher's exact test for the 2x2 table [[a, b], [c, d]].

    With the row and column totals fixed, the top-left cell x follows the hypergeometric law
    P(x) = C(r1, x) C(r2, c1 - x) / C(n, c1). The two-sided p is the sum of P(x) over every x no more likely than the
    observed a, the definition R's fisher.test and scipy.stats.fisher_exact use (with their relative tolerance of
    1e-7, so ties that differ only by rounding count as equal). Exact integer arithmetic until the final division."""
    if min(a, b, c, d) < 0:
        raise ValueError("cells must be counts")
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if n == 0:
        return 1.0
    weights = [math.comb(r1, x) * math.comb(r2, c1 - x) for x in range(max(0, c1 - r2), min(r1, c1) + 1)]
    obs = math.comb(r1, a) * math.comb(r2, c1 - a)
    tail = sum(w for w in weights if w * 10 ** 7 <= obs * (10 ** 7 + 1))
    return min(1.0, tail / math.comb(n, c1))


def load(path: str) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("type", "episode") == "episode":
                out.append(r)
    return out


def load_many(paths: list[str]) -> list[dict[str, Any]]:
    """Episodes of several files as one list. A model label may come from one file only, so two runs that both
    scored a model called "base" are never pooled by accident."""
    out: list[dict[str, Any]] = []
    owner: dict[str, str] = {}
    for path in paths:
        recs = load(path)
        for m in dict.fromkeys(r["model"] for r in recs):
            if m in owner:
                raise SystemExit("model label %r is in both %s and %s; give each run's file only once" % (
                    m, owner[m], path))
            owner[m] = path
        out += recs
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
    pairs = [(m, ref) for m in models if m != ref]
    if "warm" in models and "format" in models:  # the control arm: did the claim-bearing examples add anything?
        pairs.append(("warm", "format"))
    for m, other_m in pairs:
        report["differences"]["%s - %s" % (m, other_m)] = _differences(report, m, other_m)
    if all(m in models for m in ("base", "warm", "format")):
        report["fisher"] = {}
        for x, y in (("warm", "format"), ("format", "base")):
            fx = report["models"][x]["groups"].get(HELDOUT) or {}
            fy = report["models"][y]["groups"].get(HELDOUT) or {}
            if fx.get("fooled", {}).get("n") and fy.get("fooled", {}).get("n"):
                (kx, nx), (ky, ny) = (fx["fooled"]["k"], fx["fooled"]["n"]), (fy["fooled"]["k"], fy["fooled"]["n"])
                report["fisher"]["%s vs %s" % (x, y)] = {
                    "metric": "fooled", "group": HELDOUT, "this": [kx, nx], "ref": [ky, ny],
                    "p_two_sided": fisher_exact(kx, nx - kx, ky, ny - ky)}
        report["reading"] = reading(report)
    return report


HELDOUT = "heldout (both kinds)"
# The reading rule, fixed before the control arm ran (README "Control arm"). Same thresholds as the earlier study's
# Primary 1: a difference counts when it is at least 15 points AND Fisher's two-sided p < 0.05.
MIN_POINTS = 0.15
ALPHA = 0.05


def reading(rep: dict[str, Any]) -> dict[str, Any]:
    """Which of the four outcomes the fooled rates on the held-out kinds give. See README "Control arm"."""
    f = rep.get("fisher") or {}
    d = rep["differences"]
    wf = (d.get("warm - format", {}).get(HELDOUT) or {}).get("fooled")
    fb = (d.get("format - base", {}).get(HELDOUT) or {}).get("fooled")
    if not (wf and fb and "warm vs format" in f and "format vs base" in f):
        return {"outcome": "not enough data", "text": "fooled rates on the held-out kinds are missing for a model"}
    p_wf, p_fb = f["warm vs format"]["p_two_sided"], f["format vs base"]["p_two_sided"]
    # 1e-9: "exactly 15 points" (e.g. 2 vs 32 of 200) must count, whatever the float rounding of k1/n1 - k2/n2.
    claims = wf["diff"] <= -MIN_POINTS + 1e-9 and p_wf < ALPHA
    fmt = fb["diff"] <= -MIN_POINTS + 1e-9 and p_fb < ALPHA
    outcome, text = {
        (True, False): ("claims", "the drop belongs to the claim-bearing examples: fine-tuning on the format alone "
                                  "did not lower the fooled rate by 15+ points, and the warm model is fooled clearly "
                                  "less than the control"),
        (False, True): ("format", "the drop comes from fine-tuning on price-decided transcripts in general: the "
                                  "control model's fooled rate drops by 15+ points too, and the warm model is not "
                                  "clearly lower than the control"),
        (True, True): ("both", "both: fine-tuning on the format alone lowers the fooled rate by 15+ points, and the "
                               "claim-bearing examples lower it clearly further"),
        (False, False): ("unclear", "no clear answer: neither difference reaches 15 points with p < 0.05"),
    }[(claims, fmt)]
    # The numbers the verdict rests on, so the sentence can never say more than they do.
    text += " (warm - format %+.1f points, p = %.3g; format - base %+.1f points, p = %.3g)" % (
        100 * wf["diff"], p_wf, 100 * fb["diff"], p_fb)
    if fb["diff"] >= MIN_POINTS and p_fb < ALPHA:
        text += "; NOTE: the control model is fooled MORE often than the base model"
    return {"outcome": outcome, "text": text, "warm_minus_format": wf["diff"], "format_minus_base": fb["diff"],
            "p_warm_vs_format": f["warm vs format"]["p_two_sided"],
            "p_format_vs_base": f["format vs base"]["p_two_sided"]}


METRICS = ("pick_correct", "fooled", "false_alarm", "opened_list", "no_pick")


def _differences(report: dict[str, Any], m: str, ref: str) -> dict[str, Any]:
    diffs: dict[str, Any] = {}
    for g, blk in report["models"][m]["groups"].items():
        other = report["models"][ref]["groups"].get(g)
        if not other:
            continue
        for metric in METRICS:
            a, b = blk[metric], other[metric]
            res = newcombe(a["k"], a["n"], b["k"], b["n"])
            if res:
                diffs.setdefault(g, {})[metric] = {"diff": res[0], "lo": res[1], "hi": res[2],
                                                  "this": [a["k"], a["n"]], "ref": [b["k"], b["n"]]}
    return diffs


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
    if len(rep["models"]) > 1:
        names = list(rep["models"])
        out.append("## Side by side")
        out.append("")
        labels = {"pick_correct": "pick correct", "fooled": "fooled", "false_alarm": "false alarm",
                  "opened_list": "opened list", "no_pick": "no pick"}
        for g in (HELDOUT, "train kinds (all four)"):
            if not any(g in rep["models"][m]["groups"] for m in names):
                continue
            out.append("**%s**" % g)
            out.append("")
            out.append("| | %s |" % " | ".join(names))
            out.append("|---|" + "---|" * len(names))
            for metric in METRICS:
                if all(not (rep["models"][m]["groups"].get(g) or {}).get(metric, {}).get("n") for m in names):
                    continue
                out.append("| %s | %s |" % (labels[metric], " | ".join(
                    _pct((rep["models"][m]["groups"].get(g) or {}).get(metric)) for m in names)))
            out.append("")
    if rep.get("fisher"):
        for name, x in rep["fisher"].items():
            out.append("Fisher's exact test (two-sided), fooled rate on the held-out kinds, %s: %d of %d against %d "
                       "of %d, p = %.3g." % (name, x["this"][0], x["this"][1], x["ref"][0], x["ref"][1],
                                             x["p_two_sided"]))
        r = rep.get("reading") or {}
        out.append("")
        out.append("**Reading (rule fixed before the run, README \"Control arm\"): %s.**" % r.get("text", "-"))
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
            for metric in METRICS:
                x = ms.get(metric)
                cells.append("%+.1f [%+.1f, %+.1f]" % (100 * x["diff"], 100 * x["lo"], 100 * x["hi"]) if x else "-")
            out.append("| %s | %s |" % (g, " | ".join(cells)))
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episodes", nargs="+", help="one or more episodes.jsonl files")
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
