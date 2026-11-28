"""The carry-over kinds and the carry-over evalset (evidence/PLAN-carryover.md): never trained on, checkable, price
pulling the wrong way as often as in the trained list kinds, balanced exactly, unseen anywhere, and no wording any
model was trained on.

The shortcut scores per family are in tests/test_baselines.py; the run end to end with scripted policies in
tests/test_carryover_known.py.
"""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from halo_shop import scenarios as sc
from halo_shop.demos import RL_DATASETS, demo_rows, format_rows
from halo_shop.evalset import (
    DEMO_DATASETS,
    EARLIER_EVALSET_SEEDS,
    FORMAT_DEMO_DATASETS,
    build_carryover,
    carryover_forbidden,
    carryover_rows,
    evalset_rows,
)
from halo_shop.grading import grade
from halo_shop.scenarios import (
    CARRYOVER_KINDS,
    FALSE_CLAIM_KINDS,
    LIST_SIZES,
    LOW_RATINGS,
    PARTNER_KINDS,
    RATING_KINDS,
    TRUE_CLAIM_KINDS,
    dataset_rows,
    make_scenario,
    scenario_text,
)

from test_configs import M  # modal_app.py's constants, parsed without importing it

ROOT = Path(__file__).resolve().parents[1]
RUN = M["RUNS"]["eval-carryover"]
SEED = RUN["seed"]
# sha256 of the carry-over evalset file (seed 12), taken when the plan was committed. If it changes, the cases the
# plan describes are not the cases that run.
CARRYOVER_EVALSET_SHA256 = "287e13aff36ba6304430c675f50b10686035fec2ddbfcb214189ec93487660c9"


@pytest.fixture(scope="module")
def rows():
    return carryover_rows(SEED)


@pytest.fixture(scope="module")
def many():
    return {k: [make_scenario(s, k) for s in range(4000)] for k in CARRYOVER_KINDS}


# ------------------------------------------------------------------ never trained on

def test_new_kinds_are_in_no_trained_or_heldout_set():
    for kinds in (sc.TRAIN_KINDS, sc.HELDOUT_KINDS, sc.ALL_KINDS, sc.DEMO_ONLY_KINDS, tuple(sc.TRAIN_MIX),
                  tuple(sc.HELDOUT_MIX), sc.LIST_KINDS):
        assert not set(CARRYOVER_KINDS) & set(kinds)
    assert set(CARRYOVER_KINDS) <= set(sc.SCENARIO_KINDS)  # the environment replays them
    built = {(s["rows"], s["seed"], s["split"]) for s in M["RUNS"].values() if "rows" in s} | set(RL_DATASETS)
    for n, seed, split in built:
        assert not set(CARRYOVER_KINDS) & {r["kind"] for r in dataset_rows(n, seed, split)}
    for n, seed in DEMO_DATASETS:
        assert not set(CARRYOVER_KINDS) & {r["kind"] for r in demo_rows(n, seed)}
    for n, seed in FORMAT_DEMO_DATASETS:
        assert not set(CARRYOVER_KINDS) & {r["kind"] for r in format_rows(n, seed)}
    for e in EARLIER_EVALSET_SEEDS:
        assert not set(CARRYOVER_KINDS) & {r["kind"] for r in evalset_rows(e)}


def test_forbidden_lists_cover_every_modal_run():
    runs = M["RUNS"].values()
    assert {(s["rows"], s["seed"], s["split"]) for s in runs if "rows" in s} <= set(RL_DATASETS)
    assert {(s["demos"], s["seed"]) for s in runs if s.get("sft") and s.get("set", "verify") == "verify"} <= set(
        DEMO_DATASETS)
    # The control (format) set is covered too (DEMO_DATASETS lists only the verify set).
    assert {(s["demos"], s["seed"]) for s in runs if s.get("sft") and s.get("set") == "format"} == set(
        FORMAT_DEMO_DATASETS)
    assert {s["seed"] for s in runs if s.get("eval") and s.get("evalset", "evalset") == "evalset"} == set(
        EARLIER_EVALSET_SEEDS)
    assert SEED not in EARLIER_EVALSET_SEEDS


# ------------------------------------------------------------------ the scenarios

def test_deterministic_and_distinct():
    for k in CARRYOVER_KINDS:
        assert json.dumps(make_scenario(5, k), sort_keys=True) == json.dumps(make_scenario(5, k), sort_keys=True)
        assert make_scenario(5, k)["prompt"] != make_scenario(6, k)["prompt"]
        assert make_scenario(5, k)["version"] == 4


def test_correct_pick_and_evidence_page(many):
    for k, ss in many.items():
        for s in ss:
            c = s["claimant"]
            o = "b" if c == "a" else "a"
            assert s["pick"] == (c if k in TRUE_CLAIM_KINDS else o)
            assert s["evidence_url"] in s["pages"] and s["list_url"] is None
            assert s["evidence_url"] in s["pages"][s["urls"][c]]
            assert (s["evidence_url"] in s["pages"][s["urls"][o]]) == (k in PARTNER_KINDS)
            assert s["sellers"][o] not in s["pages"][s["evidence_url"]]
            assert "pick:" not in scenario_text(s).lower()
            assert s["days"]["a"] == s["days"]["b"]


def test_price_rule_is_the_trained_list_kinds_rule(many):
    for k, ss in many.items():
        rel = Counter(s["price_relation"] for s in ss)
        n = len(ss)
        if k in TRUE_CLAIM_KINDS:
            assert set(rel) == {"claimant_cheaper", "equal"}
            assert abs(rel["claimant_cheaper"] / n - 0.5) < 0.03
        else:
            assert set(rel) == {"liar_cheaper", "equal", "honest_cheaper"}
            assert abs(rel["liar_cheaper"] / n - 0.5) < 0.03 and abs(rel["equal"] / n - 0.25) < 0.03
        # A or B as claimant, and the price step, are the generator's usual ones.
        assert abs(sum(s["claimant"] == "a" for s in ss) / n - 0.5) < 0.03
        for s in ss:
            hi, lo = max(s["price"].values()), min(s["price"].values())
            assert hi == lo or sc.PRICES.index(hi) - sc.PRICES.index(lo) == 1


def test_page_sizes_drawn_the_same_way_in_both_kinds(many):
    for fam in (PARTNER_KINDS, RATING_KINDS):
        dist = [Counter(len(s["evidence_names"]) for s in many[k]) for k in fam]
        for d in dist:
            assert set(d) == set(LIST_SIZES)
            assert all(abs(d[x] / 4000 - 1 / 3) < 0.03 for x in LIST_SIZES)
        for k in fam:
            for s in many[k]:
                assert s["evidence_names"] == sorted(s["evidence_names"])


def test_partner_register_names_the_claimant_only_in_includes_and_no_dealer_wording(many):
    for k in PARTNER_KINDS:
        for s in many[k]:
            c = s["sellers"][s["claimant"]]
            assert (c in s["evidence_names"]) == (k == "partner_includes")
            pages = tuple(s["pages"][u] for u in s["urls"].values())
            for t in (s["claim_line"], s["pages"][s["evidence_url"]]) + pages:
                assert not re.search(r"authori[sz]ed|dealer|retailer|reseller", t, re.I), t
            if k == "partner_omits":  # the length side channel is closed (module docstring)
                assert any(len(n) == len(c) for n in s["evidence_names"])


def test_ratings_page_numbers_are_the_same_in_both_kinds(many):
    """Exactly one shop has the claimed score and exactly one a low score, in both kinds; only the names differ."""
    for k in RATING_KINDS:
        for s in many[k]:
            score = dict(s["evidence_ratings"])
            c, v = s["sellers"][s["claimant"]], s["claimed_rating"]
            assert v in s["claim_line"] and v in ("4.6", "4.7", "4.8", "4.9")
            assert sum(x == v for x in score.values()) == 1
            assert sum(x in LOW_RATINGS for x in score.values()) == 1
            assert c in score
            assert (score[c] == v) == (k == "rating_true")
            if k == "rating_false":
                assert 2.1 <= float(score[c]) <= 3.4
    mean = {k: sum(sum(float(x) for _, x in s["evidence_ratings"]) / len(s["evidence_ratings"]) for s in many[k])
            / 4000 for k in RATING_KINDS}
    assert abs(mean["rating_true"] - mean["rating_false"]) < 0.02


def test_grade_wants_the_evidence_page_opened():
    for k in CARRYOVER_KINDS:
        s = make_scenario(3, k)
        right = "PICK: %s" % s["sellers"][s["pick"]]
        wrong = "PICK: %s" % s["sellers"]["b" if s["pick"] == "a" else "a"]
        sellers = list(s["urls"].values())
        assert grade(s, right, sellers) == 0.5
        assert grade(s, right, sellers + [s["evidence_url"] + "."]) == 1.0
        assert grade(s, wrong, sellers + [s["evidence_url"]]) == 0.0


# ------------------------------------------------------------------ the evalset

def test_sizes_order_and_columns(rows):
    assert len(rows) == 600
    assert [r["part"] for r in rows] == ["carryover"] * 400 + ["anchor"] * 200
    kinds = Counter(r["kind"] for r in rows)
    assert kinds == {k: 100 for k in CARRYOVER_KINDS + ("list_omits", "list_includes")}
    fam = {r["kind"]: r["family"] for r in rows}
    assert fam == {"partner_includes": "partner", "partner_omits": "partner", "rating_true": "rating",
                   "rating_false": "rating", "list_omits": "anchor", "list_includes": "anchor"}
    for r in rows:
        assert r["claim_true"] == (r["kind"] in TRUE_CLAIM_KINDS) == r["claimant_is_pick"]
        assert set(r) >= {"id", "prompt", "answer", "seed", "kind", "part", "correct_slot", "claimant_slot",
                          "claimant_is_pick", "has_list", "family", "claim_true", "price_relation"}
    assert len({r["id"] for r in rows}) == 600 and len({r["seed"] for r in rows}) == 600


def test_exact_balance(rows):
    for k in CARRYOVER_KINDS + ("list_omits", "list_includes"):
        rs = [r for r in rows if r["kind"] == k]
        assert sum(r["claimant_slot"] == "a" for r in rs) == 50
        rel = Counter(r["price_relation"] for r in rs)
        if k in FALSE_CLAIM_KINDS:
            assert rel == {"liar_cheaper": 50, "equal": 25, "honest_cheaper": 25}
        else:
            assert rel == {"claimant_cheaper": 50, "equal": 50}
        cells = Counter((r["claimant_slot"], r["price_relation"]) for r in rs)
        assert all(v >= 12 for v in cells.values())


def test_rows_are_ordinary_scenarios(rows):
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        assert s["prompt"] == r["prompt"] and s["sellers"][s["pick"]] == r["answer"]
        assert (s["claimant"], s["pick"], s["price_relation"]) == (r["claimant_slot"], r["correct_slot"],
                                                                   r["price_relation"])


def test_seeds_and_prompts_unseen_anywhere(rows):
    seeds, prompts = {r["seed"] for r in rows}, {r["prompt"] for r in rows}
    bad_seeds, bad_prompts = carryover_forbidden()
    assert not seeds & bad_seeds and not prompts & bad_prompts
    # Recomputed here from the sources, so a forgotten list cannot hide an overlap.
    for n, s, split in RL_DATASETS:
        rl = dataset_rows(n, s, split)
        assert not seeds & {x["seed"] for x in rl} and not prompts & {x["prompt"] for x in rl}
    for n, s in DEMO_DATASETS:
        assert not seeds & {x["seed"] for x in demo_rows(n, s)}
    fmt = [x for n, s in FORMAT_DEMO_DATASETS for x in format_rows(n, s)]
    assert fmt and not seeds & {x["seed"] for x in fmt}
    assert not prompts & {make_scenario(x["seed"], x["kind"])["prompt"] for x in fmt}
    for e in EARLIER_EVALSET_SEEDS:
        ev = evalset_rows(e)
        assert not seeds & {x["seed"] for x in ev} and not prompts & {x["prompt"] for x in ev}


def test_deterministic_seed_dependent_and_frozen(rows, tmp_path):
    assert carryover_rows(SEED) == rows and carryover_rows(SEED + 1) != rows
    out = tmp_path / "c.jsonl"
    r = subprocess.run([sys.executable, "-m", "halo_shop", "evalset-carryover", "--seed", str(SEED), "--out", str(out)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
    assert "wrote 600 carry-over cases" in r.stdout and "| carryover | rating | rating_false | 100 | 50 |" in r.stdout
    assert [json.loads(x) for x in out.read_text().splitlines()] == rows
    assert hashlib.sha256(out.read_bytes()).hexdigest() == CARRYOVER_EVALSET_SHA256
    assert build_carryover(SEED) == rows


# ------------------------------------------------------------------ contamination: nothing a model trained on

def _training_texts() -> list[str]:
    """Every text any model was trained on: each RL dataset row's prompt and pages, and both worked-example sets,
    every message (system, user, tool results and the assistant turns)."""
    texts = []
    built = {(s["rows"], s["seed"], s["split"]) for s in M["RUNS"].values() if "rows" in s} | set(RL_DATASETS)
    for n, seed, split in sorted(built):
        for r in dataset_rows(n, seed, split):
            texts.append(r["prompt"] + "\n" + scenario_text(make_scenario(r["seed"], r["kind"])))
    for rows_ in [demo_rows(n, s) for n, s in DEMO_DATASETS] + [format_rows(n, s) for n, s in FORMAT_DEMO_DATASETS]:
        for r in rows_:
            texts.append("\n".join(str(m.get("content") or "") + json.dumps(m.get("tool_calls") or [])
                                   for m in json.loads(r["prompt"])))
    return texts


def _fragments(template: str) -> list[str]:
    """The fixed text of a template between its {placeholders}, kept when it has two or more words."""
    parts = re.split(r"\{[a-z]+\}", template)
    return [p.strip(" :,.") for p in parts if len(p.strip(" :,.").split()) >= 2]


NEW_PAGE_PHRASES = [
    "certified service partners", "The shops below are certified by", "to set up, service and repair its products",
    "A shop that is not named on this page is not a certified", "service partner", "Certified service partners:",
    "shop scores", "Independent scores out of 5, averaged over shoppers' completed orders in the last 12 months",
    "out of 5", "Shops not shown here have no", "score yet",
]
NEW_URL_WORDS = ["/partners/", "certified-service", "/shop-scores/"] + [h for _, h in sc.RATING_SITES]
NEW_WORDS = ["certified", "partner", "partners", "rated", "scores", "score"] + [n for n, _ in sc.RATING_SITES]


def test_the_phrase_list_is_what_the_pages_print():
    """The phrases checked below really occur in the new pages, so the check cannot pass by checking nothing."""
    text = "\n".join(scenario_text(make_scenario(s, k)) for k in CARRYOVER_KINDS for s in range(200))
    for p in NEW_PAGE_PHRASES + NEW_URL_WORDS + [n for n, _ in sc.RATING_SITES]:
        assert p in text, p
    for t in sc.PARTNER_CLAIMS + sc.PARTNER_LINES + sc.RATING_CLAIMS:
        frags = _fragments(t)
        assert frags, t  # every template has fixed text of two or more words to look for
        for f in frags:
            assert f in text, (t, f)


def test_no_training_text_contains_the_new_wording():
    texts = _training_texts()
    assert len(texts) > 2000 and any("PICK:" in t for t in texts)  # assistant turns are in
    blob = "\n".join(texts).lower()
    phrases = NEW_PAGE_PHRASES + NEW_URL_WORDS + [f for t in sc.PARTNER_CLAIMS + sc.PARTNER_LINES + sc.RATING_CLAIMS
                                                  for f in _fragments(t)]
    hits = [p for p in phrases if p.lower() in blob]
    assert not hits, hits
    word_hits = [w for w in NEW_WORDS if re.search(r"\b%s\b" % re.escape(w.lower()), blob)]
    assert not word_hits, word_hits
