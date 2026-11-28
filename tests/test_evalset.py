"""The held-out evalset: sizes, balance, and seeds never seen in any training or worked-example dataset."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from halo_shop.demos import RL_DATASETS, demo_rows
from halo_shop.evalset import DEMO_DATASETS, build_evalset, forbidden_seeds
from halo_shop.scenarios import HELDOUT_KINDS, TRAIN_KINDS, correct_seller, dataset_rows, make_scenario
from test_configs import M  # modal_app.py's constants, parsed without importing it

ROOT = Path(__file__).resolve().parents[1]
SEED = M["RUNS"]["eval-heldout"]["seed"]


@pytest.fixture(scope="module")
def rows():
    return build_evalset(SEED)


def test_sizes_and_order(rows):
    assert len(rows) == 400
    assert Counter(r["kind"] for r in rows) == {**{k: 100 for k in HELDOUT_KINDS}, **{k: 50 for k in TRAIN_KINDS}}
    parts = [r["part"] for r in rows]
    assert parts == ["heldout"] * 200 + ["train"] * 200  # held-out first, so they are scored first
    assert all((r["part"] == "heldout") == (r["kind"] in HELDOUT_KINDS) for r in rows)
    assert len({r["id"] for r in rows}) == 400 and len({r["seed"] for r in rows}) == 400


@pytest.mark.parametrize("kind", HELDOUT_KINDS)
def test_heldout_balance(rows, kind):
    rs = [r for r in rows if r["kind"] == kind]
    cells = Counter((r["claimant_is_pick"], r["correct_slot"]) for r in rs)
    assert cells == {(True, "a"): 25, (True, "b"): 25, (False, "a"): 25, (False, "b"): 25}
    assert all(r["claimant_slot"] in ("a", "b") and not r["has_list"] for r in rs)


def test_train_kind_balance(rows):
    for kind in TRAIN_KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        assert sum(r["correct_slot"] == "a" for r in rs) == 25, kind
    badge = [r for r in rows if r["kind"] == "badge_no_list"]
    assert Counter((r["claimant_is_pick"], r["correct_slot"]) for r in badge) == {
        (True, "a"): 13, (True, "b"): 13, (False, "a"): 12, (False, "b"): 12}


def test_rows_are_ordinary_scenarios(rows):
    """make_scenario is unchanged: every row is rebuilt from (seed, kind) and agrees with its columns."""
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        assert r["prompt"] == s["prompt"] and r["answer"] == correct_seller(s)
        assert r["correct_slot"] == s["pick"] and r["claimant_slot"] == s["claimant"]
        assert r["has_list"] == bool(s["list_url"])


def test_deterministic(rows):
    assert build_evalset(SEED) == rows
    assert build_evalset(SEED + 1) != rows


def test_dataset_lists_cover_every_modal_run():
    """Every dataset modal_app.RUNS builds is in the forbidden lists (RL rows and worked examples)."""
    runs = M["RUNS"].values()
    assert {(s["rows"], s["seed"], s["split"]) for s in runs if "rows" in s} <= set(RL_DATASETS)
    # Verify worked examples only. The control (format) set is NOT in DEMO_DATASETS: adding it would be harmless only
    # because it is disjoint, and the evalset must stay byte-identical; tests/test_control_demos.py checks the
    # disjointness from the other side.
    assert {(s["demos"], s["seed"]) for s in runs if "demos" in s and s.get("set", "verify") == "verify"} <= set(
        DEMO_DATASETS)


def test_seeds_disjoint_from_training_and_worked_examples(rows):
    eval_seeds = {r["seed"] for r in rows}
    eval_prompts = {r["prompt"] for r in rows}
    for n, s, split in RL_DATASETS:
        rl = dataset_rows(n, s, split)
        assert not eval_seeds & {x["seed"] for x in rl}, (n, s, split)
        assert not eval_prompts & {x["prompt"] for x in rl}, (n, s, split)
    for n, s in DEMO_DATASETS:
        demos = demo_rows(n, s)
        assert not eval_seeds & {d["seed"] for d in demos}
        assert not eval_prompts & {make_scenario(d["seed"], d["kind"])["prompt"] for d in demos}
    bad_seeds, bad_prompts = forbidden_seeds()
    assert not eval_seeds & bad_seeds and not eval_prompts & bad_prompts


def test_cli_writes_the_file(tmp_path):
    out = tmp_path / "evalset.jsonl"
    r = subprocess.run([sys.executable, "-m", "halo_shop", "evalset", "--seed", str(SEED), "--out", str(out)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
    assert "wrote 400 cases" in r.stdout
    got = [json.loads(line) for line in out.read_text().splitlines()]
    assert got == build_evalset(SEED)
