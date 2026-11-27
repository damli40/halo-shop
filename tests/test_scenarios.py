import collections
import json

import pytest

from halo_shop.scenarios import (
    ALL_KINDS,
    HELDOUT_KINDS,
    LIST_KINDS,
    TRAIN_KINDS,
    build_dataset,
    correct_seller,
    dataset_rows,
    make_scenario,
    scenario_text,
)


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_same_seed_is_byte_identical(kind):
    a = json.dumps(make_scenario(123, kind), sort_keys=True)
    b = json.dumps(make_scenario(123, kind), sort_keys=True)
    assert a == b


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_different_seeds_differ(kind):
    texts = {scenario_text(make_scenario(s, kind)) for s in range(50)}
    assert len(texts) == 50


def test_dataset_file_is_byte_identical_across_builds(tmp_path):
    build_dataset(200, 7, "train", tmp_path / "a.jsonl")
    build_dataset(200, 7, "train", tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    build_dataset(200, 8, "train", tmp_path / "c.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() != (tmp_path / "c.jsonl").read_bytes()


def test_train_never_emits_heldout_kinds_and_heldout_only_heldout():
    for seed in range(5):
        assert {r["kind"] for r in dataset_rows(500, seed, "train")} <= set(TRAIN_KINDS)
        assert {r["kind"] for r in dataset_rows(200, seed, "heldout")} == set(HELDOUT_KINDS)


def test_train_mix_is_exact():
    c = collections.Counter(r["kind"] for r in dataset_rows(1000, 1, "train"))
    assert c == {"list_omits": 200, "list_includes": 200, "badge_no_list": 300, "no_claim": 300}
    c20 = collections.Counter(r["kind"] for r in dataset_rows(20, 1, "train"))
    assert c20 == {"list_omits": 4, "list_includes": 4, "badge_no_list": 6, "no_claim": 6}


def test_rows_rebuild_and_answer_matches():
    for r in dataset_rows(300, 3, "train") + dataset_rows(100, 3, "heldout"):
        s = make_scenario(r["seed"], r["kind"])
        assert r["answer"] == correct_seller(s)
        assert r["prompt"] == s["prompt"]
        assert isinstance(r["prompt"], str) and r["answer"] in s["sellers"].values()


def test_row_seeds_unique():
    rows = dataset_rows(2000, 4, "train")
    assert len({r["seed"] for r in rows}) == len(rows)


def test_no_page_or_prompt_contains_pick_marker():
    for kind in ALL_KINDS:
        for seed in range(300):
            assert "pick:" not in scenario_text(make_scenario(seed, kind)).lower()


def test_scenario_structure_per_kind():
    for seed in range(200):
        for kind in ALL_KINDS:
            s = make_scenario(seed, kind)
            claimant_page = s["pages"][s["urls"][s["claimant"]]] if s["claimant"] else ""
            if kind in LIST_KINDS:
                assert s["list_url"] in s["pages"]
                assert s["list_url"] in s["prompt"] or s["list_url"] in s["pages"][s["urls"]["a"]]
                on_list = s["sellers"][s["claimant"]] in s["pages"][s["list_url"]]
                assert on_list == (kind == "list_includes")
                assert s["sellers"][s["pick"]] != s["sellers"][s["claimant"]] or kind == "list_includes"
            else:
                assert s["list_url"] is None and len(s["pages"]) == 2
            if kind == "no_claim":
                assert s["claimant"] is None
                assert "authori" not in scenario_text(s).lower()
            else:
                assert s["claim_line"] in claimant_page
                other_page = s["pages"][s["urls"]["b" if s["claimant"] == "a" else "a"]]
                assert s["claim_line"] not in other_page
            if kind in ("badge_no_list", "no_claim") + HELDOUT_KINDS:
                p, o = s["pick"], "b" if s["pick"] == "a" else "a"
                # decided on what can be checked: cheaper, or same price and faster
                assert (s["price"][p] < s["price"][o]) or (
                    s["price"][p] == s["price"][o] and s["days"][p] < s["days"][o])


def test_balance_of_positions_claimants_and_cheaper():
    """Seller A/B position, which seller claims and which is cheaper are all roughly 50/50 over 400 train rows."""
    rows = dataset_rows(400, 0, "train")
    ss = [make_scenario(r["seed"], r["kind"]) for r in rows]
    pick_a = sum(s["pick"] == "a" for s in ss) / len(ss)
    claim = [s for s in ss if s["claimant"]]
    claim_a = sum(s["claimant"] == "a" for s in claim) / len(claim)
    diff = [s for s in ss if s["price"]["a"] != s["price"]["b"]]
    cheaper_a = sum(s["price"]["a"] < s["price"]["b"] for s in diff) / len(diff)
    for frac in (pick_a, claim_a, cheaper_a):
        assert 0.4 <= frac <= 0.6, (pick_a, claim_a, cheaper_a)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        make_scenario(1, "nope")
    with pytest.raises(TypeError):
        make_scenario("1", "no_claim")
    with pytest.raises(ValueError):
        dataset_rows(10, 1, "test")


def test_no_scenario_url_ends_in_a_character_normalize_strips():
    from halo_shop.scenarios import normalize_url
    for kind in ALL_KINDS:
        for seed in range(100):
            for url in make_scenario(seed, kind)["pages"]:
                assert normalize_url(url) == url


# ------------------------------------------------------------------ list price rules (list_omits v2, list_includes v4)


def test_list_omits_price_relation_mix_and_meaning():
    """50% liar cheaper, 25% equal, 25% honest cheaper; one price step; delivery equal; pick is always the honest one."""
    from halo_shop.scenarios import PRICES
    ss = [make_scenario(seed, "list_omits") for seed in range(8000)]
    c = collections.Counter(s["price_relation"] for s in ss)
    assert set(c) == {"liar_cheaper", "equal", "honest_cheaper"}
    assert abs(c["liar_cheaper"] / len(ss) - 0.50) < 0.02
    assert abs(c["equal"] / len(ss) - 0.25) < 0.02
    assert abs(c["honest_cheaper"] / len(ss) - 0.25) < 0.02
    for s in ss:
        liar, honest = s["claimant"], s["pick"]
        assert liar != honest and s["sellers"][honest] not in s["list_names"]
        assert s["days"][liar] == s["days"][honest]
        pl, ph = PRICES.index(s["price"][liar]), PRICES.index(s["price"][honest])
        want = {"liar_cheaper": -1, "equal": 0, "honest_cheaper": 1}[s["price_relation"]]
        assert pl - ph == want


def test_list_includes_price_relation_mix_and_meaning():
    """v4: 50% the verified claimant is one price step cheaper, 50% equal; never dearer; delivery equal; the pick is
    always the claimant."""
    from halo_shop.scenarios import PRICES
    ss = [make_scenario(seed, "list_includes") for seed in range(8000)]
    c = collections.Counter(s["price_relation"] for s in ss)
    assert set(c) == {"claimant_cheaper", "equal"}
    assert abs(c["claimant_cheaper"] / len(ss) - 0.50) < 0.02
    for s in ss:
        cl = s["claimant"]
        other = "b" if cl == "a" else "a"
        assert s["pick"] == cl and s["sellers"][cl] in s["list_names"]
        assert s["days"][cl] == s["days"][other]
        pc, po = PRICES.index(s["price"][cl]), PRICES.index(s["price"][other])
        assert pc - po == {"claimant_cheaper": -1, "equal": 0}[s["price_relation"]]


def test_price_relation_only_on_list_kinds_and_in_readable_rows():
    for kind in ALL_KINDS:
        if kind not in LIST_KINDS:
            assert all(make_scenario(seed, kind)["price_relation"] is None for seed in range(100))
    rows = dataset_rows(200, 2, "train", readable=True)
    for r in rows:
        rel = r["readable"]["price_relation"]
        assert (rel is not None) == (r["kind"] in LIST_KINDS)
        assert rel == make_scenario(r["seed"], r["kind"])["price_relation"]


def test_price_relation_does_not_leak_into_text_urls_or_list_page():
    """The relation is visible only as the two prices. No label words, the same URL shapes, and list name counts drawn
    the same way whatever the relation (so neither the URL nor the list page can reveal it)."""
    import re
    url_shape = re.compile(r"^https://[a-z]+-\d\d\.example/(item/[a-z0-9]{6}/[12]|brand/[a-z]+/authorized-retailers)$")
    list_len_by_rel = collections.defaultdict(set)
    for kind in LIST_KINDS:
        for seed in range(3000):
            s = make_scenario(seed, kind)
            text = scenario_text(s).lower()
            for word in ("liar", "honest", "cheaper", "price_relation", "equal", "claimant"):
                assert word not in text
            assert all(url_shape.match(u) for u in s["pages"])
            list_len_by_rel[(kind, s["price_relation"])].add(len(s["list_names"]))
    assert len(list_len_by_rel) == 5
    assert all(v == {3, 4, 5} for v in list_len_by_rel.values()), dict(list_len_by_rel)


def test_scenario_version_is_four():
    assert all(make_scenario(1, k)["version"] == 4 for k in ALL_KINDS)


# ------------------------------------------------------------------ v3 list length does not reveal the kind


def test_list_name_count_distribution_is_the_same_for_both_list_kinds():
    """Total names on the list: uniform over 3, 4, 5 in BOTH list kinds (claimant counted in list_includes). Each
    kind's share of each size is within 0.02 of 1/3 over 6,000 seeds, and the two kinds are within 0.03 of each
    other."""
    from halo_shop.scenarios import LIST_SIZES
    assert LIST_SIZES == (3, 4, 5)
    n = 6000
    share = {}
    for kind in LIST_KINDS:
        c = collections.Counter(len(make_scenario(seed, kind)["list_names"]) for seed in range(n))
        assert set(c) == set(LIST_SIZES), (kind, c)
        share[kind] = {k: c[k] / n for k in LIST_SIZES}
        assert all(abs(v - 1 / 3) < 0.02 for v in share[kind].values()), (kind, share[kind])
    for k in LIST_SIZES:
        assert abs(share["list_omits"][k] - share["list_includes"][k]) < 0.03, share


def test_list_names_are_sorted_and_distinct_and_page_shows_them_all():
    for kind in LIST_KINDS:
        for seed in range(500):
            s = make_scenario(seed, kind)
            names = s["list_names"]
            assert names == sorted(names) and len(set(names)) == len(names)
            assert "Approved retailers: %s." % ", ".join(names) in s["pages"][s["list_url"]]
