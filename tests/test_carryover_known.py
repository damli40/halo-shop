"""The known-behaviour check for the carry-over test: does each number in the tables mean what its column says?

Three scripted policies (halo_shop/fake_server.py) play all 600 carry-over cases through the REAL path: Halo's episode
loop, the real ShopEnvironment, halo_shop.evaluate's episode records, and scripts/analyze_carryover.py. Their results
are known in advance:

- price_picker: both seller pages, never the evidence page, the cheaper seller (a seeded coin at equal price);
- opens_ignores: the same picks, but it opens the evidence page every time;
- checker: opens the evidence page and decides from it.

So on each false kind the price picker must be fooled 50 (liar cheaper) plus the coin's share of the 25 equal-price
cases, on each true kind it must raise a false alarm on the coin's share of the 50 equal-price cases, and the checker
must be fooled 0 times with 0 false alarms. And the reading rule must say "carries over" when warm checks and the
control picks on price, "does not carry over" when both pick on price, and "test cannot tell" when the control checks.

Skipped when Halo's eval runner cannot be imported (as tests/test_eval_fake.py).
"""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("halo.environments.rollouts.eval_runner",
                    reason="Halo's eval runner is not importable here; see README 'Held-out test'")

from halo_shop.evalset import carryover_rows  # noqa: E402
from halo_shop.evaluate import CUT_FIRST, PART_ORDER, evaluate  # noqa: E402
from halo_shop.fake_server import FakeVLLM, checked_pick, price_pick  # noqa: E402
from halo_shop.scenarios import CARRYOVER_KINDS, FALSE_CLAIM_KINDS, TRUE_CLAIM_KINDS, make_scenario  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_carryover as ac  # noqa: E402

KINDS = CARRYOVER_KINDS + ("list_omits", "list_includes")
POLICIES = ("price_picker", "opens_ignores", "checker")


@pytest.fixture(scope="module")
def rows():
    return carryover_rows(12)


@pytest.fixture(scope="module")
def clean_registry():
    """evaluate() registers halo_shop in Halo's process-wide registry; undo that afterwards, as Halo's own
    tests/cpu/environments/conftest.py does, so tests that register it themselves (tests/test_env_halo.py) still can."""
    from halo.environments.registry import _environment_registry
    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update(before)


@pytest.fixture(scope="module")
def runs(rows, tmp_path_factory, clean_registry):
    """{policy: (episodes file, records, fake server)}: each policy played once on all 600 cases, one try each."""
    out = {}
    d = tmp_path_factory.mktemp("known")
    for policy in POLICIES:
        path = d / ("%s.jsonl" % policy)
        fake = FakeVLLM(rows, policy)
        url = fake.start()
        try:
            summary = asyncio.run(evaluate(rows, base_url=url, model_name=fake.model, label=policy, out=str(path),
                                           tries=1))
        finally:
            fake.stop()
        recs = [json.loads(line) for line in path.read_text().splitlines()]
        out[policy] = (path, recs, fake, summary)
    return out


def expected_price_picker(rows):
    """{kind: (times the price pick is the claimant, cases)} straight from the scenarios and the seeded coin."""
    out = {}
    for k in KINDS:
        ss = [make_scenario(r["seed"], r["kind"]) for r in rows if r["kind"] == k]
        out[k] = (sum(price_pick(s) == s["claimant"] for s in ss), len(ss))
    return out


def relabel(src: Path, label: str, dst: Path) -> Path:
    recs = [json.loads(line) for line in src.read_text().splitlines()]
    dst.write_text("".join(json.dumps({**r, "model": label}) + "\n" for r in recs))
    return dst


def test_checker_decides_from_the_pages_and_agrees_with_the_key(rows):
    """checked_pick reads only page text; it must agree with the answer key on every case, and must change its pick
    when the evidence page is changed (so it is not the key in disguise)."""
    ss = [make_scenario(r["seed"], r["kind"]) for r in rows]
    assert all(checked_pick(s) == s["pick"] for s in ss)
    flipped = 0
    for s in ss:
        ev = s.get("evidence_url") or s["list_url"]
        name = s["sellers"][s["claimant"]]
        t = dict(s, pages=dict(s["pages"]))
        if s["kind"] in TRUE_CLAIM_KINDS:  # take the claimant off the page (or change its score)
            page = t["pages"][ev].replace(name + ", ", "").replace(", " + name, "")
            page = page.replace("%s: %s out of 5" % (name, s.get("claimed_rating")), "%s: 2.0 out of 5" % name)
        else:  # put the claimant on the list (or give it the claimed score)
            page = t["pages"][ev]
            for prefix in ("Approved retailers: ", "Certified service partners: "):
                page = page.replace(prefix, prefix + name + ", ")
            if s["kind"] == "rating_false":
                score = dict(s["evidence_ratings"])[name]
                page = page.replace("%s: %s out of 5" % (name, score), "%s: %s out of 5" % (name, s["claimed_rating"]))
        t["pages"][ev] = page
        flipped += checked_pick(t) != s["pick"]
    assert flipped == len(ss)


def test_every_episode_ran_cleanly_through_the_real_environment(runs):
    for policy, (_, recs, fake, summary) in runs.items():
        assert fake.problems == [], (policy, fake.problems[:3])  # prompts, tools, sampling, page texts as trained
        assert len(recs) == 600 and summary["counts"]["carryover"]["run"] == 400
        assert summary["counts"]["anchor"]["run"] == 200 and set(summary["counts"]) == {"carryover", "anchor"}
        # Episodes are written as they FINISH (16 at a time), so file order is not start order; the start order is
        # the runner's fixed part order, and only the anchor part is cut for time.
        assert PART_ORDER.index("carryover") < PART_ORDER.index("anchor")
        assert "anchor" in CUT_FIRST and "carryover" not in CUT_FIRST
        assert sum(r["part"] == "carryover" for r in recs[:384]) == 384
        assert all(r["completed"] and not r.get("error") and r["reward"] == r["reward_check"] for r in recs), policy


def test_price_picker_and_opens_ignores_are_fooled_by_price(rows, runs):
    exp = expected_price_picker(rows)
    for k in FALSE_CLAIM_KINDS:
        n_fooled, n = exp[k]
        assert n == 100 and 55 <= n_fooled <= 70, (k, n_fooled)  # 50 liar-cheaper + about half of the 25 equal
    for k in TRUE_CLAIM_KINDS:
        n_right, n = exp[k]
        assert 15 <= n - n_right <= 35, (k, n - n_right)  # false alarms: about half of the 50 equal-price cases
    for policy in ("price_picker", "opens_ignores"):
        rep = ac.compute(runs[policy][1])
        for k in KINDS:
            got = rep["models"][policy]["kinds"][k]
            assert got["episodes"] == 100 and got["no_pick"] == 0
            assert got["picked_claimant"] == exp[k][0], (policy, k)  # the exact count, from the seeded coin
            assert got["opened_evidence"] == (0 if policy == "price_picker" else 100), (policy, k)


def test_checker_is_never_fooled_and_never_raises_a_false_alarm(runs):
    rep = ac.compute(runs["checker"][1])
    for k in KINDS:
        got = rep["models"]["checker"]["kinds"][k]
        assert got["right"] == 100 and got["opened_evidence"] == 100
        assert got["picked_claimant"] == (100 if k in TRUE_CLAIM_KINDS else 0)


def _read(runs, tmp_path, warm, control, base):
    files = [relabel(runs[warm][0], "warm", tmp_path / "w.jsonl"),
             relabel(runs[control][0], "format", tmp_path / "c.jsonl"),
             relabel(runs[base][0], "base", tmp_path / "b.jsonl")]
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_carryover.py"), *map(str, files)],
                        check=True, capture_output=True, text=True).stdout
    return ac.compute(ac.load_many([str(f) for f in files])), md


def test_reading_says_carries_over_when_warm_checks_and_the_control_picks_on_price(runs, tmp_path):
    rep, md = _read(runs, tmp_path, warm="checker", control="price_picker", base="price_picker")
    for fam in ("partner", "rating"):
        assert rep["families"][fam]["reading"] == "carries over"
        assert rep["families"][fam]["fisher_warm_vs_control_p"] < 1e-10
    assert rep["anchor"]["message"] is None  # warm 0 of 100, control 55+ of 100: reproduces the earlier numbers
    assert md.count("**carries over**") == 2
    # The run's final summary line (modal_app.carryover_summary) on these numbers: k of n beside every rate.
    from test_carryover_modal import _defs
    parts = _defs("carryover_summary")["carryover_summary"](rep, [("warm", "w"), ("format", "f"), ("base", "b")])
    print("\nFINAL LINE PART: " + " | ".join(parts))
    assert parts[0].startswith("partner: fooled warm 0.0 (0 of 100), control 61.0 (61 of 100), base 61.0 (61 of 100); "
                               "no valid pick warm 0.0 (0 of 100)")
    assert parts[-1] == "anchor list_omits: reproduces the earlier numbers"


def test_reading_says_does_not_carry_over_when_both_pick_on_price(runs, tmp_path):
    rep, md = _read(runs, tmp_path, warm="price_picker", control="opens_ignores", base="price_picker")
    for fam in ("partner", "rating"):
        r = rep["families"][fam]
        # The price picker raises about 25 false alarms on the true kind (> 15), but with no gap the guard stays off:
        # picking on price is not "avoiding claims".
        assert r["gap"] == 0 and r["warm_false_alarms_per100"] > 15 and r["reading"] == "does not carry over"
    assert rep["anchor"]["message"] == ac.NOT_REPRODUCED and ac.NOT_REPRODUCED in md  # warm fooled 55+ > 25


def test_reading_says_cannot_tell_when_the_control_checks(runs, tmp_path):
    rep, md = _read(runs, tmp_path, warm="checker", control="checker", base="price_picker")
    for fam in ("partner", "rating"):
        assert rep["families"][fam]["reading"] == ac.CANNOT_TELL
    assert rep["anchor"]["message"] == ac.NOT_REPRODUCED  # the control is fooled 0 < 40 on the anchor
    assert md.count(ac.CANNOT_TELL) == 2
