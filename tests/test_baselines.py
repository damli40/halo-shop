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


# ------------------------------------------------------------------ f. the carry-over families (evidence/PLAN-carryover.md)
# f. Per family ("partner", "rating"), every shortcut that never matches the evidence page's names or numbers to the
#    claimant averages at most NAME_BLIND_CAP, with the evidence page fetched. If one scores higher, the generator is
#    fixed, not the cap. The price rule's 0.625 is the best by construction (the same price rule as the list kinds).

from halo_shop.baselines import (CARRYOVER_SHORTCUTS, _evidence_entries, _other, carryover_report,  # noqa: E402
                                 carryover_scenarios, carryover_table)
from halo_shop.scenarios import TRUE_CLAIM_KINDS, make_scenario  # noqa: E402


@pytest.fixture(scope="module")
def carry():
    return carryover_scenarios(10000, SEED)


@pytest.fixture(scope="module")
def carry_other():
    """A second, independent sample, to score rules learned on the first."""
    return carryover_scenarios(10000, SEED + 1)


@pytest.fixture(scope="module")
def carry_report(carry):
    rep = carryover_report(by_family=carry)
    print(carryover_table(rep))
    return rep


@pytest.mark.parametrize("family", ["partner", "rating"])
def test_f_carryover_shortcuts_capped(carry_report, family):
    over = {k: v for k, v in carry_report[family].items() if k != "correct" and v > NAME_BLIND_CAP}
    assert not over, over
    best = max(v for k, v in carry_report[family].items() if k != "correct")
    assert 0.60 <= best <= NAME_BLIND_CAP  # the price rule's 0.625 is reached, nothing above it


def test_f_carryover_correct_scores_one(carry, carry_report):
    assert carry_report["partner"]["correct"] == carry_report["rating"]["correct"] == 1.0
    assert all(correct(s) == s["pick"] for ss in carry.values() for s in ss)
    assert len(CARRYOVER_SHORTCUTS) >= 25


def _relation(s):
    c = s["claimant"]
    pc, po = s["price"][c], s["price"][_other(c)]
    return "cheaper" if pc < po else "equal" if pc == po else "dearer"


def _features(s, which):
    e = _evidence_entries(s)
    me = s["sellers"][s["claimant"]]
    vals = sorted(float(v) for _, v in e if v is not None)
    f = {"price": _relation(s), "entries": len(e), "page_chars": len(s["pages"][s["evidence_url"]]) - len(me),
         "name_chars": sum(len(n) for n, _ in e) - len(me),
         "mean_score": round(sum(vals) / len(vals), 1) if vals else None, "top_score": vals[-1] if vals else None,
         "claim_wording": s["claim_line"][:12]}
    return tuple(f[k] for k in which)


def _best_rule_on(train_ss, test_ss, which):
    """The best ANY rule on these features can do: majority vote per feature value, learned on one sample, scored on
    another (so it is not flattered by fitting the rows it is scored on)."""
    from collections import Counter, defaultdict
    tab = defaultdict(Counter)
    for s in train_ss:
        tab[_features(s, which)][s["kind"] in TRUE_CLAIM_KINDS] += 1
    right = 0
    for s in test_ss:
        c = tab.get(_features(s, which), Counter())
        right += (c[True] >= c[False]) == (s["kind"] in TRUE_CLAIM_KINDS)
    return right / len(test_ss)


NAME_BLIND_FEATURES = [("price",), ("price", "entries"), ("price", "page_chars"), ("price", "entries", "name_chars"),
                       ("price", "claim_wording"), ("price", "mean_score"), ("price", "top_score"),
                       ("price", "entries", "top_score")]


@pytest.mark.parametrize("family", ["partner", "rating"])
@pytest.mark.parametrize("which", NAME_BLIND_FEATURES)
def test_f_no_rule_on_name_blind_features_beats_the_cap(carry, carry_other, family, which):
    """Stronger than the named policies: no function of price plus page length, entry count, the register's total
    name length (the v4 side channel), the claim wording, or the page's scores (without whose they are) beats it."""
    m = _best_rule_on(carry[family], carry_other[family], which)
    print("%s %s: %.4f" % (family, which, m))
    assert m <= NAME_BLIND_CAP


def test_f_sort_position_channel_is_the_trained_lists_too(carry, carry_other):
    """Reported, not capped: on the register, "would the claimant's name sort after every name shown" (plus price and
    the count) reaches about 0.70, because a register that leaves the claimant out has one more name that is not the
    claimant. It compares the claimant's name with the register's names, so it is a partial check, not a blind
    shortcut, and the trained dealer list has the same channel at the same size, so the near family does not add it.
    It cannot be closed while both kinds show the same number of names (plan, "What this test cannot show")."""
    import random
    from collections import Counter, defaultdict

    def rank(s, names):
        me = s["sellers"][s["claimant"]]
        return (_relation(s), len(names), sum(n < me for n in names))

    def best(train_ss, test_ss, names_of):
        tab = defaultdict(Counter)
        for s in train_ss:
            tab[rank(s, names_of(s))][s["kind"] in TRUE_CLAIM_KINDS] += 1
        return sum((tab[rank(s, names_of(s))][True] >= tab[rank(s, names_of(s))][False]) ==
                   (s["kind"] in TRUE_CLAIM_KINDS) for s in test_ss) / len(test_ss)

    def lists(seed):
        r = random.Random(seed)
        return [make_scenario(r.getrandbits(40), k) for k in LIST_KINDS for _ in range(10000)]

    from halo_shop.baselines import _list_names
    partner = best(carry["partner"], carry_other["partner"],
                   lambda s: [n for n, _ in _evidence_entries(s)])
    trained = best(lists(1), lists(2), _list_names)
    print("sort position + price + count: register %.4f, trained dealer list %.4f" % (partner, trained))
    assert abs(partner - trained) < 0.02 and partner < 0.75
