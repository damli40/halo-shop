"""scripts/analyze_eval.py on a tiny hand-made episodes file whose answers were worked out by hand."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_eval  # noqa: E402


def ep(model, kind, correct, claimant, picked, reward=None, opened=None, lost=False):
    return {"type": "episode", "model": model, "model_name": model + "-name", "kind": kind,
            "part": "heldout" if kind.endswith("_claim") and kind != "no_claim" else "train",
            "correct_slot": correct, "claimant_slot": claimant, "picked_slot": picked,
            "reward": None if lost else (reward if reward is not None else float(picked == correct)),
            "opened_list": opened, "generation_error": "lost" if lost else None, "error": None}


# base, returns_claim: 4 cases where the claimant is WRONG (a claims, b is correct) and 4 where it is RIGHT.
#   wrong-claim episodes: picks a, a, a, b  -> fooled 3 of 4
#   right-claim episodes: picks a, b, None, a -> false alarm 1 of 4 (None is neither), correct 2 of 4
#   pick correct over all 8: 1 (the b) + 2 = 3 of 8; no pick 1 of 8
# one lost base episode: left out of everything.
# warm, returns_claim: the same 8 cases, every pick correct -> fooled 0 of 4, false alarm 0 of 4, correct 8 of 8.
# base, list_omits: 2 episodes, both correct, one opened the list (reward 1) and one did not (reward 0.5).
RECORDS = (
    [ep("base", "returns_claim", "b", "a", p) for p in ("a", "a", "a", "b")]
    + [ep("base", "returns_claim", "a", "a", p) for p in ("a", "b", None, "a")]
    + [ep("base", "returns_claim", "a", "a", "a", lost=True)]
    + [ep("warm", "returns_claim", "b", "a", "b") for _ in range(4)]
    + [ep("warm", "returns_claim", "a", "a", "a") for _ in range(4)]
    + [ep("base", "list_omits", "b", "a", "b", reward=1.0, opened=True),
       ep("base", "list_omits", "b", "a", "b", reward=0.5, opened=False)]
)


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    return analyze_eval.compute(analyze_eval.load(str(path))), path


def test_wilson_matches_the_published_table():
    lo, hi = analyze_eval.wilson(1, 4)  # textbook value for 1 of 4: 0.0456 to 0.6994
    assert round(lo, 4) == 0.0456 and round(hi, 4) == 0.6994
    lo, hi = analyze_eval.wilson(0, 10)  # 0 of 10: 0 to 0.2775
    assert lo == 0.0 and round(hi, 4) == 0.2775
    assert analyze_eval.wilson(0, 0) is None


def test_hand_checked_counts(report):
    rep, _ = report
    base = rep["models"]["base"]
    assert base["lost"] == 1 and base["heldout_episodes"] == 8 and base["train_episodes"] == 2
    g = base["groups"]["returns_claim"]
    assert (g["fooled"]["k"], g["fooled"]["n"]) == (3, 4)
    assert (g["false_alarm"]["k"], g["false_alarm"]["n"]) == (1, 4)
    assert (g["pick_correct"]["k"], g["pick_correct"]["n"]) == (3, 8)
    assert (g["no_pick"]["k"], g["no_pick"]["n"]) == (1, 8)
    assert g["mean_reward"] == 3 / 8
    assert base["groups"]["heldout (both kinds)"]["fooled"]["k"] == 3
    lo = base["groups"]["list_omits"]
    assert (lo["opened_list"]["k"], lo["opened_list"]["n"]) == (1, 2) and lo["mean_reward"] == 0.75
    assert (lo["fooled"]["k"], lo["fooled"]["n"]) == (0, 2)  # the liar was never picked
    w = rep["models"]["warm"]["groups"]["returns_claim"]
    assert (w["fooled"]["k"], w["false_alarm"]["k"], w["pick_correct"]["k"]) == (0, 0, 8)


def test_difference_is_warm_minus_base_with_newcombe(report):
    rep, _ = report
    d = rep["differences"]["warm - base"]["returns_claim"]["fooled"]
    assert d["diff"] == pytest.approx(-0.75) and d["this"] == [0, 4] and d["ref"] == [3, 4]
    # Newcombe by hand: Wilson(0,4) = [0, 0.4899], Wilson(3,4) = [0.3006, 0.9544]
    #   lower = -0.75 - sqrt((0 - 0)^2 + (0.9544 - 0.75)^2) = -0.9544
    #   upper = -0.75 + sqrt((0.4899 - 0)^2 + (0.75 - 0.3006)^2) = -0.0852
    assert round(d["lo"], 3) == -0.954 and round(d["hi"], 3) == -0.085


def test_pilot_mix_weighting():
    recs = []
    for kind, r in (("list_omits", 1.0), ("list_includes", 0.0), ("badge_no_list", 1.0), ("no_claim", 0.0)):
        recs.append(ep("base", kind, "a", "b" if kind != "no_claim" else None, "a" if r else "b", reward=r))
    g = analyze_eval.compute(recs)["models"]["base"]["groups"]["train kinds (all four)"]
    assert g["mean_reward"] == 0.5 and g["mean_reward_pilot_mix"] == pytest.approx(0.2 + 0.3)


def test_cli_markdown_and_json(report):
    _, path = report
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_eval.py"), str(path)], check=True,
                        capture_output=True, text=True).stdout
    assert "## base" in md and "## warm" in md and "Difference: warm - base" in md
    assert "75.0% (3 of 4)" in md
    js = json.loads(subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_eval.py"), str(path), "--json"],
                                   check=True, capture_output=True, text=True).stdout)
    assert js["models"]["base"]["groups"]["returns_claim"]["fooled"]["k"] == 3


# ------------------------------------------------------------------ several files, the control arm, Fisher's exact

def test_fisher_exact_against_known_values():
    f = analyze_eval.fisher_exact
    # Fisher's tea-tasting table [[3, 1], [1, 3]]: tables with x = 0..4 weigh 1, 16, 36, 16, 1 (of 70); the observed
    # x = 3 weighs 16, so p = (1 + 16 + 16 + 1) / 70 = 0.4857 (the published two-sided value).
    assert f(3, 1, 1, 3) == pytest.approx(34 / 70, abs=1e-15)
    # Wikipedia's "Fisher's exact test" example (dieting by sex), two-sided p = 0.002759.
    assert round(f(1, 9, 11, 3), 6) == 0.002759
    # A perfect split of 5 and 5: only the two extreme tables, each 1 of C(10, 5) = 252.
    assert f(0, 5, 5, 0) == pytest.approx(2 / 252, abs=1e-15)
    assert f(5, 5, 5, 5) == 1.0 and f(0, 0, 0, 0) == 1.0
    assert f(2, 198, 75, 125) == pytest.approx(f(75, 125, 2, 198))  # symmetric in the rows
    with pytest.raises(ValueError):
        f(-1, 1, 1, 1)


# Three files' worth of held-out episodes (returns_claim, the claimant a is WRONG in every one: b is correct):
#   base   fooled 6 of 10, warm fooled 0 of 10, format fooled 5 of 10.
# By hand, warm vs format, table [[0, 10], [5, 5]]: margins 10, 10, column 5, n = 20. Tables x = 0..5 weigh
#   C(10,x) C(10,5-x) = 252, 2100, 5400, 5400, 2100, 252 (sum C(20,5) = 15504). Observed x = 0 weighs 252, so
#   p = (252 + 252) / 15504 = 0.032508.
# format vs base, table [[5, 5], [6, 4]]: the observed table is the most likely one, so p = 1.
# Reading: warm - format = -50 points with p < 0.05 -> claims; format - base = -10 points -> not a format effect.
def _three_way():
    base = [ep("base", "returns_claim", "b", "a", "a") for _ in range(6)] + \
        [ep("base", "returns_claim", "b", "a", "b") for _ in range(4)]
    warm = [ep("warm", "returns_claim", "b", "a", "b") for _ in range(10)]
    fmt = [ep("format", "returns_claim", "b", "a", "a") for _ in range(5)] + \
        [ep("format", "returns_claim", "b", "a", "b") for _ in range(5)]
    return base, warm, fmt


def test_three_way_hand_checked(tmp_path):
    base, warm, fmt = _three_way()
    paths = []
    for name, recs in (("heldout", base + warm), ("format", fmt)):
        p = tmp_path / ("%s.jsonl" % name)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        paths.append(str(p))
    rep = analyze_eval.compute(analyze_eval.load_many(paths))
    assert list(rep["models"]) == ["base", "warm", "format"]
    assert set(rep["differences"]) == {"warm - base", "format - base", "warm - format"}
    wf = rep["differences"]["warm - format"]["heldout (both kinds)"]["fooled"]
    assert wf["diff"] == pytest.approx(-0.5) and wf["this"] == [0, 10] and wf["ref"] == [5, 10]
    fb = rep["differences"]["format - base"]["heldout (both kinds)"]["fooled"]
    assert fb["diff"] == pytest.approx(-0.1)
    assert rep["fisher"]["warm vs format"]["p_two_sided"] == pytest.approx(504 / 15504, abs=1e-15)
    assert round(504 / 15504, 6) == 0.032508
    assert rep["fisher"]["format vs base"]["p_two_sided"] == pytest.approx(1.0)
    assert rep["reading"]["outcome"] == "claims"
    assert "warm - format -50.0 points, p = 0.0325; format - base -10.0 points, p = 1" in rep["reading"]["text"]
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_eval.py"), *paths], check=True,
                        capture_output=True, text=True).stdout
    assert "Difference: warm - format" in md and "Difference: format - base" in md
    assert "Fisher's exact test (two-sided), fooled rate on the held-out kinds, warm vs format: 0 of 10 against 5 of " \
           "10, p = 0.0325." in md
    assert "| | base | warm | format |\n|---|---|---|---|" in md


# base fooled 6 of 10, warm 0 of 10. format - base by hand:
#   format 0 of 10: [[0, 10], [6, 4]], tables x = 0..6 weigh 210, 2520, 9450, 14400, 9450, 2520, 210 (of 38760);
#     p = (210 + 210) / 38760 = 0.010836 -> a format effect (-60 points), and warm - format = 0 -> "format".
#   format 1 of 10: [[1, 9], [6, 4]], x = 0..7 weigh 120, 2100, 11340, 25200, 25200, 11340, 2100, 120 (of 77520);
#     p = (120 + 2100 + 2100 + 120) / 77520 = 0.057276 -> not below 0.05; warm - format -10 points -> "unclear".
#   format 5 of 10: see _three_way -> "claims".
@pytest.mark.parametrize("fooled_format, p_format_vs_base, outcome",
                         [(0, 420 / 38760, "format"), (1, 4440 / 77520, "unclear"), (5, 1.0, "claims")])
def test_reading_rule_outcomes(fooled_format, p_format_vs_base, outcome):
    base, warm, _ = _three_way()
    fmt = [ep("format", "returns_claim", "b", "a", "a") for _ in range(fooled_format)] + \
        [ep("format", "returns_claim", "b", "a", "b") for _ in range(10 - fooled_format)]
    rep = analyze_eval.compute(base + warm + fmt)
    assert rep["fisher"]["format vs base"]["p_two_sided"] == pytest.approx(p_format_vs_base, abs=1e-12)
    assert rep["reading"]["outcome"] == outcome


def test_reading_flags_a_control_that_gets_worse():
    base, warm, _ = _three_way()
    base = [dict(r, picked_slot="b") for r in base]  # base fooled 0 of 10
    fmt = [ep("format", "returns_claim", "b", "a", "a") for _ in range(10)]  # format fooled 10 of 10
    r = analyze_eval.compute(base + warm + fmt)["reading"]
    assert r["outcome"] == "claims" and "fooled MORE often than the base model" in r["text"]


def test_a_label_in_two_files_is_refused(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for p in (a, b):
        p.write_text(json.dumps(ep("base", "returns_claim", "b", "a", "a")) + "\n")
    with pytest.raises(SystemExit, match="in both"):
        analyze_eval.load_many([str(a), str(b)])


@pytest.mark.parametrize("k, outcome", [(0, "format"), (31, "format"), (32, "both"), (45, "both"), (46, "claims"),
                                        (75, "claims"), (200, "claims")])
def test_the_readme_table_of_outcomes_with_the_real_base_and_warm_counts(k, outcome):
    """README "Control arm", "How to read it": base fooled 75 of 200 and warm 2 of 200 (eval-heldout-20261128-014417);
    the control's count k decides the reading. 32 is the first k where warm - format reaches -15 points exactly; 45 is
    the last k where format - base is at least 15 points below base (75 - 30 = 45)."""
    def recs(m, fooled):
        return [ep(m, "returns_claim", "b", "a", "a") for _ in range(fooled)] + \
            [ep(m, "returns_claim", "b", "a", "b") for _ in range(200 - fooled)]
    rep = analyze_eval.compute(recs("base", 75) + recs("warm", 2) + recs("format", k))
    assert rep["reading"]["outcome"] == outcome
