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
