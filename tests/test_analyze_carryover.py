"""scripts/analyze_carryover.py: the counts per kind, and the reading rule fixed in evidence/PLAN-carryover.md,
on hand-built episodes whose answers are known."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_carryover as ac  # noqa: E402
from analyze_eval import fisher_exact  # noqa: E402

FALSE = {"partner": "partner_omits", "rating": "rating_false"}
TRUE = {"partner": "partner_includes", "rating": "rating_true"}


def eps(model, kind, n, claimant, other=0, opened=0, lost=0):
    """n scored episodes: `claimant` pick the claimant, `other` the other seller, the rest no valid pick."""
    out = []
    for i in range(n + lost):
        slot = "a" if i < claimant else "b" if i < claimant + other else None
        true = kind in ("partner_includes", "rating_true", "list_includes")
        out.append({"type": "episode", "model": model, "model_name": model + "-name", "kind": kind,
                    "case_id": "%s-%d" % (kind, i), "claimant_slot": "a", "correct_slot": "a" if true else "b",
                    "picked_slot": slot, "opened_evidence": i < opened, "opened_list": i < opened, "reward": 0.0,
                    "error": "Timeout" if i >= n else None})
    return out


def records(fooled, false_alarms, anchor=None, missing=()):
    """fooled / false_alarms: {model: count of 100} for both families; anchor: {model: fooled on list_omits}."""
    anchor = anchor or {"warm": 10, "format": 62, "base": 73}
    out = []
    for m in ("base", "warm", "format"):
        if m in missing:
            continue
        for fam in ("partner", "rating"):
            out += eps(m, FALSE[fam], 100, fooled[m], other=100 - fooled[m])
            out += eps(m, TRUE[fam], 100, 100 - false_alarms[m], other=false_alarms[m])
        out += eps(m, "list_omits", 100, anchor[m], other=100 - anchor[m])
        out += eps(m, "list_includes", 100, 100, other=0)
    return out


@pytest.mark.parametrize("w,c,fa,text", [
    (0, 29, 0, ac.CANNOT_TELL),
    (0, 29.9, 0, ac.CANNOT_TELL),
    (60, 29, 40, ac.CANNOT_TELL),            # the gate stops everything, guard included
    (0, 30, 0, "carries over"),
    (10, 40, 0, "carries over"),             # gap exactly 30
    (11, 40, 0, "partly carries over"),      # gap 29
    (30, 40, 0, "partly carries over"),      # gap exactly 10
    (31, 40, 0, "does not carry over"),      # gap 9
    (50, 40, 0, "does not carry over"),      # warm worse than the control
    (0, 62, 15, "carries over"),             # 15 false alarms: not above 15
    (0, 62, 16, "carries over but warm avoids claims rather than checking them"),
    (60, 62, 25, "does not carry over"),
    (None, 62, 0, "not enough data (a model is missing)"),
])
def test_reading_rule_boundaries(w, c, fa, text):
    assert ac.reading(w, c, fa) == text


@pytest.mark.parametrize("w,c,msg", [(10, 62, None), (25, 40, None), (26, 62, ac.NOT_REPRODUCED),
                                     (10, 39, ac.NOT_REPRODUCED)])
def test_anchor_check_boundaries(w, c, msg):
    assert ac.anchor_check(w, c) == msg
    assert ac.NOT_REPRODUCED == "this run does not reproduce the earlier numbers (earlier: warm 10, control 62)"


def test_hand_checked_counts_and_fisher():
    recs = records({"base": 70, "warm": 12, "format": 60}, {"base": 5, "warm": 3, "format": 8})
    recs += eps("warm", "rating_false", 0, 0, lost=4)  # lost episodes are left out of every count
    rep = ac.compute(recs)
    k = rep["models"]["warm"]["kinds"]["partner_omits"]
    assert k == {"episodes": 100, "right": 88, "picked_claimant": 12, "picked_other": 88, "no_pick": 0,
                 "opened_evidence": 0}
    assert rep["models"]["warm"]["lost"] == 4
    f = rep["families"]["partner"]
    assert f["fooled_per100"] == {"warm": 12, "format": 60, "base": 70} and f["gap"] == 48
    assert f["reading"] == "carries over"
    assert f["fisher_warm_vs_control_p"] == pytest.approx(fisher_exact(12, 88, 60, 40))
    assert rep["anchor"]["message"] is None


def test_no_pick_counts_as_a_false_alarm_and_is_shown_apart():
    recs = records({"base": 70, "warm": 0, "format": 60}, {"base": 0, "warm": 0, "format": 0})
    recs = [r for r in recs if not (r["model"] == "warm" and r["kind"] == "rating_true")]
    recs += eps("warm", "rating_true", 100, 80, other=4)  # 16 with no valid pick
    rep = ac.compute(recs)
    k = rep["models"]["warm"]["kinds"]["rating_true"]
    assert (k["picked_claimant"], k["picked_other"], k["no_pick"]) == (80, 4, 16)
    assert rep["families"]["rating"]["warm_false_alarms_per100"] == 20
    assert rep["families"]["rating"]["reading"] == "carries over but warm avoids claims rather than checking them"
    assert rep["families"]["partner"]["reading"] == "carries over"


def test_lost_episodes_turn_counts_into_rates():
    recs = [r for r in records({"base": 70, "warm": 10, "format": 60}, {"base": 0, "warm": 0, "format": 0})
            if not (r["model"] == "format" and r["kind"] == "partner_omits")]
    recs += eps("format", "partner_omits", 50, 15, other=35, lost=50)  # 15 of 50 remaining = 30 per 100
    rep = ac.compute(recs)
    assert rep["families"]["partner"]["fooled_per100"]["format"] == 30
    assert rep["families"]["partner"]["reading"] == "partly carries over"  # gap 20


def test_missing_model_and_anchor_message():
    rep = ac.compute(records({"base": 70, "warm": 10, "format": 60}, {"base": 0, "warm": 0, "format": 0},
                             missing=("format",)))
    assert rep["families"]["partner"]["reading"] == "not enough data (a model is missing)"
    rep = ac.compute(records({"base": 70, "warm": 10, "format": 60}, {"base": 0, "warm": 0, "format": 0},
                             anchor={"warm": 30, "format": 62, "base": 70}))
    assert rep["anchor"]["message"] == ac.NOT_REPRODUCED


def test_cli_markdown_and_json(tmp_path):
    p = tmp_path / "episodes.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records({"base": 70, "warm": 10, "format": 60},
                                                                {"base": 0, "warm": 0, "format": 0})))
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_carryover.py"), str(p)], check=True,
                        capture_output=True, text=True).stdout
    assert md.startswith("# Carry-over test")
    assert "| partner | partner_omits | 10.0 (10 of 100) | 60.0 (60 of 100) | 70.0 (70 of 100) | 50.0 |" in md
    assert "**carries over**" in md and "opened the evidence page" in md and "—" not in md
    js = json.loads(subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_carryover.py"), str(p), "--json"],
                                   check=True, capture_output=True, text=True).stdout)
    assert js["families"]["rating"]["reading"] == "carries over"


def test_plan_states_the_rule_the_code_applies():
    plan = " ".join((ROOT / "evidence" / "PLAN-carryover.md").read_text(encoding="utf-8").split())
    for s in (ac.CANNOT_TELL, "carries over", "partly carries over", "does not carry over", ac.AVOIDS,
              ac.NOT_REPRODUCED, "C is below 30", "30 or more", "10 to 29", "below 10", "exceed 15 of 100",
              "more than 25 of 100", "fewer than 40 of 100", "$4.84", "$2.42", "30 minutes"):
        assert s in plan, s
    assert "—" not in plan  # no em dashes
    assert (ac.GATE_CONTROL_FOOLED, ac.CARRIES, ac.PARTLY, ac.GUARD_FALSE_ALARMS, ac.ANCHOR_WARM_MAX,
            ac.ANCHOR_CONTROL_MIN) == (30, 30, 10, 15, 25, 40)


def test_second_guard_no_valid_pick_on_the_false_kind():
    base = {"base": 70, "warm": 0, "format": 60}
    recs = [r for r in records(base, {"base": 0, "warm": 0, "format": 0})
            if not (r["model"] == "warm" and r["kind"] == "partner_omits")]
    recs += eps("warm", "partner_omits", 100, 0, other=89)  # 11 name no seller: never "fooled"
    rep = ac.compute(recs)
    f = rep["families"]["partner"]
    assert f["fooled"]["warm"]["k"] == 0 and f["no_pick_false_kind"]["warm"]["k"] == 11
    assert f["reading"] == "carries over " + ac.NO_SELLER
    assert f["right_gap"] == 89 - 40  # warm right 89, control right 40
    assert rep["families"]["rating"]["reading"] == "carries over"
    assert ac.reading(0, 60, 0, 10) == "carries over"  # 10 is not above 10
    assert ac.reading(0, 60, 20, 11) == "carries over %s %s" % (ac.AVOIDS, ac.NO_SELLER)
    assert ac.reading(55, 60, 0, 50) == "does not carry over"  # no gap: nothing to qualify
    assert ac.reading(0, 20, 0, 50) == ac.CANNOT_TELL


def test_rates_compare_exactly_and_print_on_the_right_side():
    from fractions import Fraction
    assert ac.per100(1, 3) == Fraction(100, 3)
    # 29.96 would print as 30.0 with one decimal: shown with three so it stays below the gate.
    assert ac.fmt(Fraction(2996, 100)) == "29.960" and ac.fmt(Fraction(2996, 100)) < "30"
    assert ac.fmt(Fraction(1504, 100)) == "15.040"  # 15.0 would read as "not above 15"
    assert ac.fmt(Fraction(61)) == "61.0" and ac.fmt(Fraction(2345, 100)) == "23.4"
    assert ac.fmt_kn({"k": 30, "n": 99}) == "30.3 (30 of 99)"
    assert ac.reading(Fraction(0), Fraction(2996, 100), 0, 0) == ac.CANNOT_TELL
    assert ac.reading(Fraction(0), Fraction(30), 0, 0) == "carries over"


def test_anchor_cut_for_time_is_named_as_such():
    recs = [r for r in records({"base": 70, "warm": 10, "format": 60}, {"base": 0, "warm": 0, "format": 0})
            if not (r["model"] == "format" and r["kind"] == "list_omits" and int(r["case_id"].split("-")[1]) >= 40)]
    rep = ac.compute(recs)
    assert rep["anchor"]["cut_for_time"] and rep["anchor"]["message"] == ac.ANCHOR_CUT
    assert ac.ANCHOR_CUT == "anchor not checked (cases cut for time)"
    # Base's anchor cut does not matter: the check reads warm and the control only.
    recs = [r for r in records({"base": 70, "warm": 10, "format": 60}, {"base": 0, "warm": 0, "format": 0})
            if not (r["model"] == "base" and r["kind"] == "list_omits")]
    assert ac.compute(recs)["anchor"]["message"] is None
