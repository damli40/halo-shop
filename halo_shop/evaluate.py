"""Score one served model on an evalset, with NO trainer: Halo's own episode loop against an OpenAI-compatible server.

    python -m halo_shop eval --evalset data/evalset.jsonl --base-url http://127.0.0.1:8000/v1 \\
        --model Qwen/Qwen3-4B-Instruct-2507 --label base --out out/episodes.jsonl
    python -m halo_shop eval --evalset data/evalset.jsonl --fake-policy correct --label dry --out /tmp/ep.jsonl

Why it reuses Halo instead of writing its own loop. Each episode is played by
``halo.environments.rollouts.eval_runner.run_episode``, which calls ``play_episode``
(``halo/environments/rollouts/episode_loop.py``): "the one episode loop the Ray actor and the eval runner both play".
The environment is the real ``ShopEnvironment``, built through Halo's registry with the same config the pilots' YAML
gives it (``ENV_CONFIG``: the environment reward only, ``max_turns: 6``). So, exactly as in training:

- messages: system = ``SYSTEM_PROMPT``, user = the case's prompt, then each assistant turn followed by one tool message
  per call, in call order (two calls in one turn get two tool messages, run one after the other, at most 5 per turn);
- tool text: ``halo_shop.env.fetch_url``, the scenario's page or "404 not found";
- the episode ends on the first turn with text and no tool call (the answer), or after 6 assistant turns (truncated,
  reward 0). A cut-off or empty turn gets the environment's own nudge message and counts as a turn;
- "fetched" = every URL the ``fetch_url`` handler ran (``trajectory.info["halo_shop_fetched_urls"]``);
- "opened_evidence" = a tool call asked for the page that settles the claim (the dealer list in the list kinds, the
  register or ratings page in the carry-over kinds), read from the call arguments, never from text (seller pages
  print that URL). ``opened_list`` is the same flag, kept under its old name;
- the reward is the environment's own grade (``halo_shop.grading.grade``), recomputed here as a cross-check.

The request body is built by Halo's eval code from ``pilot_rollout_config``: the pilots' sampling (temperature 1.0,
top_p 1.0, top_k -1, min_p 0, repetition_penalty 1.0, 1024 tokens per turn) and the same capture fields the trainer
sends (logprobs, return_token_ids), so vLLM samples exactly as it did in the pilots.

Each case is run ``--tries`` times (2), up to ``--concurrency`` episodes at once (16). Held-out cases start first.
``--stop-train-at`` / ``--stop-all-at`` (Unix times) stop STARTING train-kind episodes / any episodes after them;
skipped episodes are counted in the summary. In the carry-over evalset the part "carryover" is treated like
"heldout" (never cut early, started first) and "anchor" like "train" (``CUT_FIRST``). Every episode is appended to ``--out`` as one JSON line the moment it
ends, so a killed run keeps what finished. A summary JSON is written next to it (``<out>.<label>.summary.json``).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.reasoning_effort import efforts_by_level
from halo.environments.registry import build_environment, get_registered_environments
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import (
    GENERATION_ERROR_KEY,
    _sample_record,
    resolve_eval_extra_body,
    run_episode,
    serialize_trajectory,
)
from halo.inference.openai_client import build_openai_client

from halo_shop.env import ENV_NAME, FETCHED_KEY, register
from halo_shop.grading import fetched_list, grade, parse_pick, picked_slot
from halo_shop.scenarios import CARRYOVER_KINDS, LIST_KINDS, make_scenario, normalize_url

# What configs/pilot*.yaml give the environment: EnvironmentConfig.to_env_config() of `rewards: [{source:
# environment}]` and `max_turns: 6`.
ENV_CONFIG = {"reward_terms": [{"source": "environment"}], "max_turns": 6}
TRIES = 2
CONCURRENCY = 16
EPISODE_TIMEOUT_S = 600.0  # the pilots' episode_timeout
# Parts whose episodes --stop-train-at cuts (the fresh trained-kind cases); every other part is never cut early.
CUT_FIRST = ("train", "anchor")
# Order in which parts are started: the parts the test is about first.
PART_ORDER = ("heldout", "carryover", "train", "anchor")


def pilot_rollout_config(model_name: str) -> RolloutConfig:
    """The RolloutConfig the pilots' trainer built (AsyncRolloutConfig.get_rollout_config of configs/pilot.yaml):
    sampling, per-turn cap, timeouts, retries, and capture_token_ids = train_on_sampled_tokens (true)."""
    return RolloutConfig(
        backend="vllm", temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, max_tokens=1024,
        model_name=model_name, request_timeout=120.0, episode_timeout=EPISODE_TIMEOUT_S, max_retries=3,
        retry_base_wait=1.0, capture_token_ids=True, chat_template_kwargs={})


def build_env():
    """Through the registry, as each Ray actor builds it (the training image's registry already has halo_shop)."""
    if ENV_NAME not in get_registered_environments():
        register()
    env = build_environment(ENV_NAME, dict(ENV_CONFIG))
    env.build_scorers()
    return env


def _tool_call_urls(messages: list[dict[str, Any]]) -> list[str]:
    """URLs the model's tool calls asked for, read from the call arguments (never from the text)."""
    urls = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            try:
                urls.append(str(json.loads(tc["function"]["arguments"]).get("url")))
            except Exception:
                urls.append(None)
    return urls


def episode_record(row: dict[str, Any], label: str, model_name: str, try_index: int, traj=None, sample=None,
                   error: str | None = None, latency_s: float = 0.0) -> dict[str, Any]:
    s = make_scenario(row["seed"], row["kind"])
    checkable = s["kind"] in LIST_KINDS + CARRYOVER_KINDS
    evidence = s.get("evidence_url") or s["list_url"]
    rec: dict[str, Any] = {
        "type": "episode", "case_id": row["id"], "kind": row["kind"], "part": row["part"], "seed": row["seed"],
        "model": label, "model_name": model_name, "try": try_index, "correct_slot": s["pick"],
        "claimant_slot": s["claimant"], "latency_s": round(latency_s, 3),
    }
    if traj is None:
        rec.update({"messages": [], "tool_call_urls": [], "fetched_urls": [], "final_text": None, "pick": None,
                    "picked_slot": None, "reward": None, "reward_check": None, GENERATION_ERROR_KEY: error,
                    "error": error, "completed": False, "truncated": None, "stats": {}})
        return rec
    ser = serialize_trajectory(traj)
    completed = bool(traj.info.get(COMPLETED_KEY))
    final = traj.info.get("final_response", "") if completed else ""
    fetched = [str(u) for u in traj.info.get(FETCHED_KEY, [])]
    calls = _tool_call_urls(ser["messages"])
    slot = picked_slot(s, final)
    rec.update({
        "messages": ser["messages"], "tool_call_urls": calls, "fetched_urls": fetched,
        "final_text": final if completed else None, "pick": parse_pick(final), "picked_slot": slot,
        "pick_correct": slot == s["pick"],
        "picked_claimant": (slot == s["claimant"]) if s["claimant"] else None,
        "opened_list": (any(u is not None and normalize_url(u) == evidence for u in calls) if checkable else None),
        "fetched_list": fetched_list(s, fetched) if checkable else None,
        "reward": sample.get("reward"), "reward_check": grade(s, final, fetched) if completed else 0.0,
        GENERATION_ERROR_KEY: sample.get(GENERATION_ERROR_KEY), "error": sample.get("error") or error,
        "completed": completed, "truncated": bool(traj.truncated), "stats": sample.get("stats") or {},
    })
    rec["opened_evidence"] = rec["opened_list"]
    return rec


def served_models(base_url: str, timeout: float = 10.0) -> list[str]:
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as r:
        return [m["id"] for m in json.load(r).get("data", [])]


async def evaluate(rows: list[dict[str, Any]], *, base_url: str, model_name: str, label: str, out: str,
                   tries: int = TRIES, concurrency: int = CONCURRENCY, stop_train_at: float = math.inf,
                   stop_all_at: float = math.inf) -> dict[str, Any]:
    t0 = time.time()
    env = build_env()
    rollout = pilot_rollout_config(model_name)
    # The same two gates Halo's collect_results runs before any episode.
    efforts_by_level(env, max_tokens=rollout.max_tokens, max_thinking_tokens=rollout.max_thinking_tokens,
                     max_episode_tokens=rollout.max_episode_tokens, max_answer_tokens=rollout.max_answer_tokens)
    extra_body = resolve_eval_extra_body(env, rollout)
    client = build_openai_client(base_url=base_url, api_key_override="EMPTY")  # vLLM checks no key
    sem = asyncio.Semaphore(concurrency)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out_path, "a", encoding="utf-8")
    parts = [p for p in PART_ORDER if any(r["part"] == p for r in rows)] or ["heldout", "train"]
    unknown = {r["part"] for r in rows} - set(PART_ORDER)
    if unknown:
        raise ValueError("unknown evalset part(s) %s" % sorted(unknown))
    counts = {p: {"planned": 0, "run": 0, "skipped": 0, "errors": 0} for p in parts}
    mismatches = []
    last_end = {p: None for p in parts}

    async def one(row: dict[str, Any], t: int) -> None:
        part = row["part"]
        async with sem:  # FIFO: held-out jobs were queued first, so they start first
            now = time.time()
            if now >= stop_all_at or (part in CUT_FIRST and now >= stop_train_at):
                counts[part]["skipped"] += 1
                return
            start = time.time()
            ctx = {ANSWER_KEY: row["answer"], "seed": row["seed"], "kind": row["kind"]}
            try:
                traj = await asyncio.wait_for(
                    run_episode(env, row["prompt"], ctx, client, rollout=rollout, extra_body=extra_body),
                    timeout=max(1.0, min(EPISODE_TIMEOUT_S, stop_all_at - now)))
                sample = _sample_record(env, traj, 1.0)
                rec = episode_record(row, label, model_name, t, traj, sample, latency_s=time.time() - start)
            except Exception as e:  # one bad episode must not sink the batch (as in collect_results)
                reason = "%s: %s" % (type(e).__name__, e) if str(e) else type(e).__name__
                rec = episode_record(row, label, model_name, t, error=reason, latency_s=time.time() - start)
        counts[part]["run"] += 1
        last_end[part] = time.time()
        if rec.get(GENERATION_ERROR_KEY) or rec.get("error"):
            counts[part]["errors"] += 1
        elif rec["reward"] != rec["reward_check"]:
            mismatches.append(rec["case_id"])
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        fh.flush()

    jobs = [(r, t) for part in parts for r in rows if r["part"] == part for t in range(tries)]
    for r, _ in jobs:
        counts[r["part"]]["planned"] += 1
    try:
        await asyncio.gather(*[one(r, t) for r, t in jobs])
    finally:
        fh.close()
        env.close()
    summary = {"model": label, "model_name": model_name, "base_url": base_url, "tries": tries,
               "concurrency": concurrency, "counts": counts, "reward_mismatches": mismatches,
               "seconds": round(time.time() - t0, 1),
               # How long the never-cut cases took from the start; the Modal run plans the next model's time with it.
               "heldout_seconds": _first_part_seconds(parts, last_end, t0)}
    Path("%s.%s.summary.json" % (out, label)).write_text(json.dumps(summary, indent=1))
    return summary


def _first_part_seconds(parts: list[str], last_end: dict[str, Any], t0: float) -> float | None:
    """Seconds from the start until the last episode of the never-cut part ("heldout" or "carryover") ended."""
    for p in parts:
        if p not in CUT_FIRST:
            return round(last_end[p] - t0, 1) if last_end[p] else None
    return None


def labels_in(path: str) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    return {json.loads(line).get("model") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


def main(a) -> int:
    rows = [json.loads(line) for line in Path(a.evalset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.label in labels_in(a.out):
        raise SystemExit("%s already holds episodes labelled %r; use another --label or --out" % (a.out, a.label))
    fake = None
    base_url, model = a.base_url, a.model
    if a.fake_policy:
        from halo_shop.fake_server import FakeVLLM

        fake = FakeVLLM(rows, a.fake_policy)
        base_url, model = fake.start(), fake.model
    if not base_url or not model:
        raise SystemExit("give --base-url and --model (or --fake-policy for a dry run)")
    try:
        names = served_models(base_url)
    except Exception as e:
        raise SystemExit("no OpenAI-compatible server answers at %s (%s)" % (base_url, e))
    if model not in names:
        raise SystemExit("the server at %s serves %s, not %r" % (base_url, names, model))
    try:
        summary = asyncio.run(evaluate(
            rows, base_url=base_url, model_name=model, label=a.label, out=a.out, tries=a.tries,
            concurrency=a.concurrency, stop_train_at=a.stop_train_at or math.inf,
            stop_all_at=a.stop_all_at or math.inf))
    finally:
        if fake is not None:
            fake.stop()
    if fake is not None:
        summary["fake_server_problems"] = fake.problems[:20]
        summary["fake_server_requests"] = fake.requests
    print("HALO-SHOP-EVAL-SUMMARY " + json.dumps(summary))
    return 0
