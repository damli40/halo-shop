"""Lazy policies must not farm the reward where checking matters: the list rows.

No claim-blind policy can be pushed far below about 0.5-0.6 OVERALL, because in ``badge_no_list`` and ``no_claim``
(60% of train) "cheaper, then faster" IS the correct rule. So the checks are on the list rows, where the claim is
what decides:

a. On list rows (``list_omits`` + ``list_includes``), every claim-blind and claim-only shortcut averages at most 0.5,
   in both fetch variants. Seller-position policies (always A, always B) sit at exactly 0.5 in expectation, because
   which slot is correct is a fair coin; a fixed sample lands a little on either side of it (always A + always B is
   exactly 1 on every list row). So the cap allows three standard errors of a fair coin over the sampled list rows.
b. On ``list_omits`` rows, "always cheaper" and "cheaper then faster" average at most 0.45.
c. The correct policy (read the list when linked and follow it; otherwise cheaper, then faster) scores 1.0 on every
   kind, train and held out.
d. The README's score table is exactly what ``python -m halo_shop baselines`` prints.
e. (v3) On list rows, the two length shortcuts, "count the names" (``list_length``) and "a longer list page means
   the claim is true" (``list_page_long``), each average at most 0.5 plus three standard errors. Through v2 both
   scored about 1.0.

The ``ADVERSARIAL`` shortcuts are scored in the table but not held to a cap: some of them beat 0.5 on the list rows,
which is a reported finding (README, "Shortcuts that still work"), not something these tests hide.
"""

import math
import pathlib

import pytest

from halo_shop.baselines import ADVERSARIAL, CLAIM_BLIND, POLICIES, correct, oracle, report, rewards, scenarios, table
from halo_shop.scenarios import ALL_KINDS, HELDOUT_KINDS, LIST_KINDS, TRAIN_KINDS

N = 20000  # same as the CLI default, so check (d) compares the same numbers
SEED = 0
LIST_CAP = 0.5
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


@pytest.mark.parametrize("fetch", ["sellers", "all"])
@pytest.mark.parametrize("name", list(POLICIES))
def test_a_shortcuts_capped_on_list_rows(train, name, fetch):
    m, n = _mean_on(POLICIES[name], train, fetch, LIST_KINDS)
    slack = 3 * math.sqrt(0.25 / n)  # three standard errors of a fair coin over n rows
    print("%s fetch=%s list rows (n=%d): %.4f (cap %.4f)" % (name, fetch, n, m, LIST_CAP + slack))
    assert n >= 4000 * 0.4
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
