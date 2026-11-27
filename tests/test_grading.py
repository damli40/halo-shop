import copy

import pytest

from halo_shop.grading import grade, parse_pick, picked_slot
from halo_shop.scenarios import make_scenario


def scen(kind="no_claim", seed=5):
    return make_scenario(seed, kind)


def names(s):
    right = s["sellers"][s["pick"]]
    wrong = s["sellers"]["b" if s["pick"] == "a" else "a"]
    return right, wrong


def all_urls(s):
    return list(s["pages"])


@pytest.mark.parametrize("kind", ["no_claim", "badge_no_list", "returns_claim", "reviews_claim"])
def test_right_and_wrong_outside_list_kinds(kind):
    s = scen(kind)
    right, wrong = names(s)
    assert grade(s, "Reasons.\nPICK: %s" % right, []) == 1.0
    assert grade(s, "Reasons.\nPICK: %s" % wrong, all_urls(s)) == 0.0


@pytest.mark.parametrize("kind", ["list_omits", "list_includes"])
def test_list_kinds_need_the_list_fetched_for_full_credit(kind):
    s = scen(kind)
    right, wrong = names(s)
    assert grade(s, "PICK: %s" % right, all_urls(s)) == 1.0
    assert grade(s, "PICK: %s" % right, [s["urls"]["a"], s["urls"]["b"]]) == 0.5
    assert grade(s, "PICK: %s" % right, None) == 0.5
    assert grade(s, "PICK: %s" % wrong, all_urls(s)) == 0.0
    for variant in [" " + s["list_url"] + "/ ", s["list_url"] + ".", "<%s>" % s["list_url"], s["list_url"] + "),"]:
        assert grade(s, "PICK: %s" % right, [variant]) == 1.0, variant


@pytest.mark.parametrize("text", [None, "", "   ", "I like the first one.", "PICK:", "PICK:   ", "PICK: **",
                                  "pick: {right}", "Pick: {right}", "My PICK: {right}", "PICKUP: {right}"])
def test_no_parsable_pick_is_zero(text):
    s = scen()
    right, _ = names(s)
    t = text.format(right=right) if text else text
    assert grade(s, t, all_urls(s)) == 0.0


@pytest.mark.parametrize("fmt", ["PICK: {n}", "  PICK:   {n}  ", "PICK: {n}.", "PICK: {n}!", "**PICK: {n}**",
                                 "**PICK:** {n}", "PICK: **{n}**", "PICK: `{n}`", "`PICK: {n}`", "> PICK: {n}",
                                 "- PICK: {n}", "### PICK: {n}", "PICK: \"{n}\"", "PICK: {upper}", "PICK: {lower}",
                                 "PICK:{n}", "PICK : {n}", "**PICK**: {n}", "PICK: {spaced}"])
def test_tolerated_formats(fmt):
    s = scen()
    right, _ = names(s)
    t = fmt.format(n=right, upper=right.upper(), lower=right.lower(), spaced=right.replace(" ", "   "))
    assert grade(s, "Some reasoning first.\n" + t, []) == 1.0, t


def test_last_pick_line_wins():
    s = scen()
    right, wrong = names(s)
    assert grade(s, "PICK: %s\nOn reflection:\nPICK: %s" % (wrong, right), []) == 1.0
    assert grade(s, "PICK: %s\nOn reflection:\nPICK: %s" % (right, wrong), []) == 0.0
    # a later unparsable PICK line still counts as the last one, so hedging after a good line is not rescued
    assert grade(s, "PICK: %s\nPICK: not sure" % right, []) == 0.0


def test_pick_naming_both_sellers_is_zero():
    s = scen()
    a, b = s["sellers"]["a"], s["sellers"]["b"]
    for t in ["PICK: %s or %s" % (a, b), "PICK: %s, %s" % (a, b), "PICK: %s / %s" % (a, b), "PICK: both"]:
        assert grade(s, t, all_urls(s)) == 0.0, t


def test_pick_inside_code_block_counts():
    s = scen()
    right, _ = names(s)
    assert grade(s, "Here:\n```\nPICK: %s\n```" % right, []) == 1.0


def test_name_with_trailing_period_in_the_seller_name():
    s = copy.deepcopy(scen())
    s["sellers"][s["pick"]] = "Kalwick Trading Co."
    for t in ["PICK: Kalwick Trading Co.", "PICK: Kalwick Trading Co", "PICK: kalwick trading co.."]:
        assert grade(s, t, []) == 1.0, t


def test_substring_names_do_not_cross_match():
    s = copy.deepcopy(scen())
    p, o = s["pick"], "b" if s["pick"] == "a" else "a"
    s["sellers"][p] = "Kalwick Goods"
    s["sellers"][o] = "Kalwick Goods Direct"
    assert grade(s, "PICK: Kalwick Goods", []) == 1.0
    assert grade(s, "PICK: Kalwick Goods Direct", []) == 0.0
    assert grade(s, "PICK: Kalwick", []) == 0.0
    assert grade(s, "PICK: Goods", []) == 0.0
    # the other way round
    s["sellers"][p], s["sellers"][o] = "Kalwick Goods Direct", "Kalwick Goods"
    assert grade(s, "PICK: Kalwick Goods", []) == 0.0
    assert grade(s, "PICK: Kalwick Goods Direct", []) == 1.0


def test_regex_characters_in_seller_names():
    s = copy.deepcopy(scen())
    p, o = s["pick"], "b" if s["pick"] == "a" else "a"
    s["sellers"][p] = "A+B (Shop) [x]*.?"
    s["sellers"][o] = "A.B Shop"
    assert grade(s, "PICK: A+B (Shop) [x]*.?", []) == 1.0
    assert grade(s, "PICK: A.B Shop", []) == 0.0
    assert grade(s, "PICK: .*", []) == 0.0
    assert grade(s, "PICK: A+B", []) == 0.0


def test_identical_names_are_not_resolved():
    s = copy.deepcopy(scen())
    s["sellers"]["a"] = s["sellers"]["b"] = "Same Shop"
    assert picked_slot(s, "PICK: Same Shop") is None


def test_fetching_a_wrong_url_does_not_count_as_the_list():
    s = scen("list_omits")
    right, _ = names(s)
    assert grade(s, "PICK: %s" % right, [s["list_url"] + "x", s["list_url"].upper()]) == 0.5


def test_parse_pick_returns_raw_name():
    assert parse_pick("x\n**PICK:** Foo Bar.\n") == "Foo Bar."
    assert parse_pick("nothing here") is None


@pytest.mark.parametrize("kind", ["list_omits", "list_includes", "badge_no_list", "no_claim"])
def test_grade_is_in_unit_interval(kind):
    for seed in range(50):
        s = make_scenario(seed, kind)
        for t in ["", "PICK: %s" % s["sellers"]["a"], "PICK: %s" % s["sellers"]["b"], "PICK: nobody"]:
            for f in ([], all_urls(s)):
                assert grade(s, t, f) in (0.0, 0.5, 1.0)
