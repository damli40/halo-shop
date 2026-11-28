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
