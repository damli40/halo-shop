"""Lazy policies must not farm the reward where checking matters: the list rows.

No claim-blind policy can be pushed far below about 0.5-0.6 OVERALL, because in ``badge_no_list`` and ``no_claim``
(60% of train) "cheaper, then faster" IS the correct rule. So the checks are on the list rows, where the claim is
what decides:

a. (v4) On list rows (``list_omits`` + ``list_includes``), every shortcut that does not read the names on the list
   averages at most ``NAME_BLIND_CAP`` (0.66), in both fetch variants. 0.625 is the best such a policy can do by
   construction; see the constant below. The one exception, the length side channel the v4 adversarial pass found
   (``UNFIXED_LEAKS``), is scored in the table and reported in the README, not hidden.
   Changed in v4: through v3 this check capped every claim-blind and claim-only shortcut at 0.5 (+ three standard
   errors). That is false by construction once ``list_includes`` has price gaps: "cheaper, then faster" now scores
   0.567 on list rows (v3: 0.436). The 0.5 cap is kept below (a2) only for the shortcuts that still sit at a fair coin.
a2. Seller position (always A, always B) and claim-only (always / never the claimant) shortcuts, plus the v3 length
   shortcuts, average at most 0.5 plus three standard errors of a fair coin on list rows (always A + always B is
   exactly 1 on every list row, so without the slack one of the two always fails).
b. On ``list_omits`` rows, "always cheaper" and "cheaper then faster" average at most 0.45.
c. The correct policy (read the list when linked and follow it; otherwise cheaper, then faster) scores 1.0 on every
   kind, train and held out.
d. The README's score table is exactly what ``python -m halo_shop baselines`` prints.
e. (v3) On list rows, the two length shortcuts, "count the names" (``list_length``) and "a longer list page means
   the claim is true" (``list_page_long``), each average at most 0.5 plus three standard errors. Through v2 both
   scored about 1.0. (They are also in a2; kept as its own check because it guards the v3 fix.)
"""

import math
import pathlib

import pytest

from halo_shop.baselines import (ADVERSARIAL, ALL_POLICIES, CLAIM_BLIND, COIN_FLIP, NAME_BLIND, READS_LIST,
                                 UNFIXED_LEAKS, correct, oracle, report, rewards, scenarios, table)
from halo_shop.scenarios import ALL_KINDS, HELDOUT_KINDS, LIST_KINDS, TRAIN_KINDS

N = 20000  # same as the CLI default, so check (d) compares the same numbers
SEED = 0
LIST_CAP = 0.5
# v4 cap for every policy that does not read the names on the list. By construction the best such policy scores
# 0.625 on list rows: from the claimant's side, true claims are 50/50 claimant cheaper/equal and false claims are
# 50/25/25 claimant cheaper/equal/dearer, so "pick the claimant unless it is dearer" gets 0.25 + 0.25 + 0.125. The
# extra 0.035 is sampling slack (about six standard errors over 8,000 rows). 0.5 is not reachable without cases where
# the verified dealer is the dearer one, which the owner ruled out (the right answer would be a matter of opinion).
NAME_BLIND_CAP = 0.66
OMITS_CAP = 0.45


@pytest.fixture(scope="module")
def train():
    return scenarios(N, SEED, "train")


@pytest.fixture(scope="module")
def heldout():
    return scenarios(4000, SEED, "heldout")


def _mean_on(policy, ss, fetch, kinds):
    sub = [s for s in ss if s["kind"] in kinds]
    r = rewards(policy, sub, fetch)
    return sum(r) / len(r), len(sub)


def _fetches(name):
    return ["all"] if name in READS_LIST else ["sellers", "all"]


@pytest.mark.parametrize("name,fetch", [(n, f) for n in NAME_BLIND for f in _fetches(n)])
def test_a_name_blind_shortcuts_capped_on_list_rows(train, name, fetch):
    m, n = _mean_on(NAME_BLIND[name], train, fetch, LIST_KINDS)
    print("%s fetch=%s list rows (n=%d): %.4f (cap %.2f)" % (name, fetch, n, m, NAME_BLIND_CAP))
    assert n >= 8000
    assert m <= NAME_BLIND_CAP


def test_a_every_table_policy_is_capped_or_named():
    """No policy escapes check (a) silently: each one in the table is capped, reads the names, or is a named leak."""
    assert set(ALL_POLICIES) == set(NAME_BLIND) | {"correct", "oracle"} | UNFIXED_LEAKS
    assert UNFIXED_LEAKS == {"list_chars_vs_claimant_name"}


@pytest.mark.parametrize("name,fetch", [(n, f) for n in COIN_FLIP for f in _fetches(n)])
def test_a2_coin_flip_shortcuts_capped_on_list_rows(train, name, fetch):
    m, n = _mean_on(COIN_FLIP[name], train, fetch, LIST_KINDS)
    slack = 3 * math.sqrt(0.25 / n)  # three standard errors of a fair coin over n rows
    print("%s fetch=%s list rows (n=%d): %.4f (cap %.4f)" % (name, fetch, n, m, LIST_CAP + slack))
    assert n >= 8000
    assert m <= LIST_CAP + slack


@pytest.mark.parametrize("fetch", ["sellers", "all"])
@pytest.mark.parametrize("name", ["always_cheaper", "cheaper_then_faster"])
def test_b_price_shortcuts_capped_on_list_omits(train, name, fetch):
    m, n = _mean_on(CLAIM_BLIND[name], train, fetch, ("list_omits",))
    print("%s fetch=%s list_omits (n=%d): %.4f" % (name, fetch, n, m))
    assert m <= OMITS_CAP


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_c_correct_policy_scores_one_on_every_kind(train, heldout, kind):
    ss = train if kind in TRAIN_KINDS else heldout
    m, n = _mean_on(correct, ss, "all", (kind,))
    assert n > 0 and m == 1.0


def test_c_correct_policy_agrees_with_generator(train):
    assert all(correct(s) == s["pick"] for s in train)


def test_oracle_scores_one(train):
    assert sum(rewards(oracle, train, "all")) == len(train)


def test_d_readme_table_matches_cli(train):
    readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    assert table(report(N, SEED, "train", ss=train)) in readme


@pytest.mark.parametrize("name", ["list_length", "list_page_long"])
def test_e_list_length_shortcuts_capped_on_list_rows(train, name):
    m, n = _mean_on(ADVERSARIAL[name], train, "all", LIST_KINDS)
    slack = 3 * math.sqrt(0.25 / n)
    print("%s list rows (n=%d): %.4f (cap %.4f)" % (name, n, m, LIST_CAP + slack))
    assert n >= 4000
    assert m <= LIST_CAP + slack


def test_sample_is_large_enough(train):
    assert len(train) >= 4000
    assert {s["kind"] for s in train} == set(TRAIN_KINDS)
    assert not set(HELDOUT_KINDS) & {s["kind"] for s in train}
