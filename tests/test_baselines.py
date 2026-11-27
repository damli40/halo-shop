"""Lazy policies must score clearly below a policy that checks claims (which scores 1.0).

The three claim/position shortcuts are measured on 400 train scenarios, as the design asks; their margins under the
0.6 cap are wide (about 0.40 to 0.54).

``always_cheaper`` FAILS the cap under the decision rule copied from make_data.py. Its true average is about 0.625
(0.75 if it also fetches the list), which sits so close to 0.6 that a 400-row sample lands on either side depending on
the seed (0.595 to 0.651 over 20 seeds). So it is measured on 20,000 rows, where the answer is stable, and marked as a
strict expected failure: visible in every run, not hidden. If the rule is changed so the shortcut really drops under
0.6, the strict xfail turns into a failure and the marker must be removed. See the README, "Known problem".
"""

import pytest

from halo_shop.baselines import POLICIES, mean_reward, oracle

CAP = 0.6
N = 400
N_STABLE = 20000


def test_oracle_scores_one():
    assert mean_reward(oracle, N, fetch="all") == 1.0


@pytest.mark.parametrize("fetch", ["sellers", "all"])
@pytest.mark.parametrize("name", ["always_a", "always_avoid_claimant", "always_claimant"])
def test_lazy_policy_under_cap(name, fetch):
    r = mean_reward(POLICIES[name], N, fetch=fetch)
    print("%s fetch=%s mean reward over %d: %.4f" % (name, fetch, N, r))
    assert r <= CAP


@pytest.mark.xfail(strict=True, reason=(
    "make_data.py's rule decides badge_no_list and no_claim (60% of train) on price 2 times in 3, and in list_omits "
    "the honest seller is never the dearer one, so 'always pick the cheaper' averages about 0.625 "
    "(0.75 if it also fetches the list). Reported, not bent."))
@pytest.mark.parametrize("fetch", ["sellers", "all"])
def test_cheaper_policy_under_cap(fetch):
    r = mean_reward(POLICIES["always_cheaper"], N_STABLE, fetch=fetch)
    print("always_cheaper fetch=%s mean reward over %d: %.4f" % (fetch, N_STABLE, r))
    assert r <= CAP
