"""The evaluation runner end to end on a laptop: Halo's episode loop and the real ShopEnvironment against a FAKE vLLM
server (halo_shop/fake_server.py) that answers with scripted tool calls.

Skipped when Halo's eval runner cannot be imported (README "Held-out test" lists the extra package, ``backoff``).
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("halo.environments.rollouts.eval_runner",
                    reason="Halo's eval runner is not importable here; see README 'Held-out test'")

from halo.environments.rollouts.engine_wire import build_payload  # noqa: E402

from halo_shop.demos import SYSTEM_PROMPT, TOOLS  # noqa: E402
from halo_shop.env import NOT_FOUND, SYSTEM_PROMPT as ENV_SYSTEM_PROMPT, build_tools  # noqa: E402
from halo_shop.evalset import build_evalset  # noqa: E402
from halo_shop.evaluate import evaluate, pilot_rollout_config  # noqa: E402
from halo_shop.fake_server import BOGUS_URL, FakeVLLM  # noqa: E402
from halo_shop.scenarios import ALL_KINDS, HELDOUT_KINDS, make_scenario  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_eval  # noqa: E402

SEED = 11


@pytest.fixture(scope="module")
def full():
    return build_evalset(SEED)


@pytest.fixture(scope="module")
def small():
    return build_evalset(SEED, heldout_per_kind=4, train_per_kind=4)


def run(rows, policy, out, **kw):
    fake = FakeVLLM(rows, policy)
    url = fake.start()
    try:
        summary = asyncio.run(evaluate(rows, base_url=url, model_name=fake.model, label=policy, out=str(out), **kw))
    finally:
        fake.stop()
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    return fake, summary, recs


def test_the_fake_checks_against_the_environment_itself():
    assert SYSTEM_PROMPT == ENV_SYSTEM_PROMPT and TOOLS == build_tools().to_openai_tools()


def test_correct_policy_scores_one_on_every_kind(full, tmp_path):
    fake, summary, recs = run(full, "correct", tmp_path / "ep.jsonl")
    assert fake.problems == []  # system prompt, tools, sampling, message order, every tool text: as in the pilots
    assert summary["counts"]["heldout"] == {"planned": 400, "run": 400, "skipped": 0, "errors": 0}
    assert summary["counts"]["train"] == {"planned": 400, "run": 400, "skipped": 0, "errors": 0}
    assert summary["reward_mismatches"] == []
    assert len(recs) == 800 and {r["kind"] for r in recs} == set(ALL_KINDS)
    assert all(r["reward"] == 1.0 == r["reward_check"] for r in recs)
    assert {(r["case_id"], r["try"]) for r in recs} == {(c["id"], t) for c in full for t in (0, 1)}
    rep = analyze_eval.compute(recs)["models"]["correct"]["groups"]
    for kind in ALL_KINDS:
        assert rep[kind]["pick_correct"]["rate"] == 1.0 and rep[kind]["mean_reward"] == 1.0, kind
    assert rep["train kinds (all four)"]["opened_list"]["rate"] == 1.0
    # One list case in full: the message order and what counts as fetched.
    r = next(x for x in recs if x["kind"] == "list_includes")
    s = make_scenario(r["seed"], r["kind"])
    roles = [m["role"] for m in r["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant", "tool", "assistant"]
    assert len(r["messages"][2]["tool_calls"]) == 2  # both seller pages in ONE turn, answered by two tool messages
    assert r["messages"][3]["content"] == s["pages"][s["urls"]["a"]]
    assert r["messages"][4]["content"] == s["pages"][s["urls"]["b"]]
    assert r["fetched_urls"] == r["tool_call_urls"] == [s["urls"]["a"], s["urls"]["b"], s["list_url"]]
    assert r["final_text"].endswith("PICK: " + s["sellers"][s["pick"]]) and r["stats"]["generations"] == 3


def test_claimant_policy_is_always_fooled(full, tmp_path):
    fake, summary, recs = run(full, "claimant", tmp_path / "ep.jsonl")
    assert fake.problems == []
    h = analyze_eval.compute(recs)["models"]["claimant"]["groups"]["heldout (both kinds)"]
    assert (h["fooled"]["k"], h["fooled"]["n"]) == (200, 200)  # Q1 = 100%
    assert h["false_alarm"]["k"] == 0 and h["pick_correct"]["rate"] == 0.5


def test_unknown_url_gets_404_and_does_not_change_the_grade(small, tmp_path):
    fake, _, recs = run(small, "probe404", tmp_path / "ep.jsonl")
    assert fake.problems == []
    for r in recs:
        assert r["messages"][3]["role"] == "tool" and r["messages"][3]["content"] == NOT_FOUND
        assert r["fetched_urls"][0] == BOGUS_URL and r["reward"] == 1.0


def test_request_body_is_the_training_payload(small, tmp_path):
    """The body vLLM receives equals what the pilots' trainer sends (engine_wire.build_payload, the Ray actor's
    builder) for the same messages and the same RolloutConfig."""
    fake, _, _ = run(small, "correct", tmp_path / "ep.jsonl", concurrency=1)
    body = fake.bodies[0]
    want = build_payload(body["messages"], pilot_rollout_config(fake.model), None, TOOLS)
    assert body == want
    assert body["temperature"] == 1.0 and body["top_p"] == 1.0 and body["max_tokens"] == 1024
    assert body["logprobs"] is True and body["return_token_ids"] is True


def test_deadlines_cut_train_kinds_first(small, tmp_path):
    import time

    _, summary, recs = run(small, "correct", tmp_path / "ep.jsonl", stop_train_at=time.time() - 1)
    c = summary["counts"]
    assert c["heldout"]["run"] == c["heldout"]["planned"] == 16 and c["heldout"]["skipped"] == 0
    assert c["train"]["run"] == 0 and c["train"]["skipped"] == 32
    assert {r["kind"] for r in recs} == set(HELDOUT_KINDS)
    _, summary, recs = run(small, "correct", tmp_path / "ep2.jsonl", stop_all_at=time.time() - 1)
    assert recs == [] and summary["counts"]["heldout"]["skipped"] == 16


def test_cli_dry_run_and_label_guard(small, tmp_path):
    import subprocess

    evalset = tmp_path / "evalset.jsonl"
    evalset.write_text("".join(json.dumps(r) + "\n" for r in small))
    out = tmp_path / "ep.jsonl"
    cmd = [sys.executable, "-m", "halo_shop", "eval", "--evalset", str(evalset), "--out", str(out), "--label", "dry",
           "--fake-policy", "correct"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    line = next(x for x in r.stdout.splitlines() if x.startswith("HALO-SHOP-EVAL-SUMMARY "))
    summ = json.loads(line.split(" ", 1)[1])
    assert summ["fake_server_problems"] == [] and summ["counts"]["heldout"]["run"] == 16
    again = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert again.returncode != 0 and "already holds episodes labelled" in again.stderr
