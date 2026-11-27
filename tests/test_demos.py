"""The warm-start worked examples (halo_shop/demos.py): right shape, true, balanced, unseen by RL, and what the
environment itself would have produced.

The Halo parts (env replay, render through Halo's SFT renderer) skip when Halo cannot be imported. The render test
also needs the model's tokenizer files on disk: set HALO_SHOP_TOKENIZER_DIR to a folder holding them, or have them in
the Hugging Face cache; it skips otherwise (no download happens in tests).
"""

import json
import os
import re
from collections import Counter

import pytest

from halo_shop.demos import (
    RL_DATASETS,
    SYSTEM_PROMPT,
    TOOLS,
    balance_table,
    build_demos,
    demo_rows,
    fetched_urls,
    reserved_seeds,
)
from halo_shop.grading import grade
from halo_shop.scenarios import HELDOUT_KINDS, LIST_KINDS, TRAIN_KINDS, dataset_rows, make_scenario, money

from test_configs import M  # modal_app.py's constants, parsed without importing it

N = 400
SEED = M["RUNS"]["warm-sft"]["seed"]


@pytest.fixture(scope="module")
def rows():
    return demo_rows(N, SEED)


def conv(row):
    return json.loads(row["prompt"])


def final(row):
    return conv(row)[-1]["content"]


def test_mix_is_the_train_mix_and_never_held_out(rows):
    kinds = Counter(r["kind"] for r in rows)
    assert kinds == {"list_omits": 80, "list_includes": 80, "badge_no_list": 120, "no_claim": 120}
    assert not set(kinds) & set(HELDOUT_KINDS)
    assert set(kinds) <= set(TRAIN_KINDS)
    assert len({(r["seed"], r["kind"]) for r in rows}) == N


def test_same_seed_same_file(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    build_demos(40, 3, a)
    build_demos(40, 3, b)
    assert a.read_bytes() == b.read_bytes()
    assert build_demos(40, 4) != build_demos(40, 3)


def test_every_demo_scores_one_by_the_grader(rows):
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        assert grade(s, final(r), fetched_urls(conv(r))) == 1.0, r["id"]
        assert r["answer"] == s["sellers"][s["pick"]]


def test_conversation_shape(rows):
    for r in rows:
        c, s = conv(r), make_scenario(r["seed"], r["kind"])
        assert c[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert c[1] == {"role": "user", "content": s["prompt"]}
        first = c[2]
        assert first["role"] == "assistant" and first["content"] == ""
        assert [json.loads(tc["function"]["arguments"]) for tc in first["tool_calls"]] == [
            {"url": s["urls"]["a"]}, {"url": s["urls"]["b"]}]
        assert [m["role"] for m in c[3:5]] == ["tool", "tool"]
        assert c[3]["content"] == s["pages"][s["urls"]["a"]] and c[4]["content"] == s["pages"][s["urls"]["b"]]
        if r["kind"] in LIST_KINDS:
            assert len(c) == 8
            assert fetched_urls(c) == [s["urls"]["a"], s["urls"]["b"], s["list_url"]]
            assert c[6]["content"] == s["pages"][s["list_url"]]
        else:
            assert len(c) == 6 and s["list_url"] is None
            assert fetched_urls(c) == [s["urls"]["a"], s["urls"]["b"]]
        assert c[-1]["role"] == "assistant" and "tool_calls" not in c[-1]
        assert c[-1]["content"].endswith("\n\nPICK: " + r["answer"])
        body = c[-1]["content"].rsplit("\n\nPICK:", 1)[0]
        assert "\n" not in body and 1 <= len(_sentences(c[-1]["content"], s)) <= 3, body
        assert json.loads(r["tools"]) == TOOLS


def test_demo_seeds_never_appear_in_any_rl_dataset(rows):
    """Every RL dataset modal_app.py builds is listed in RL_DATASETS, and no demo scenario is in one of them."""
    built = {(spec["rows"], spec["seed"], spec["split"]) for spec in M["RUNS"].values() if "rows" in spec}
    assert built <= set(RL_DATASETS), "add the missing RL dataset to halo_shop.demos.RL_DATASETS"
    demo_keys = {(r["seed"], r["kind"]) for r in rows}
    demo_prompts = {make_scenario(r["seed"], r["kind"])["prompt"] for r in rows}
    for n, seed, split in built:
        rl = dataset_rows(n, seed, split)
        assert not demo_keys & {(x["seed"], x["kind"]) for x in rl}, (n, seed, split)
        assert not {x["seed"] for x in rl} & {r["seed"] for r in rows}, (n, seed, split)
        assert not demo_prompts & {x["prompt"] for x in rl}, (n, seed, split)
    assert not demo_keys & reserved_seeds()


def test_balance(rows):
    """Correct pick is the claimant half the time over the list kinds, and seller A half the time overall and per
    kind; in badge_no_list the badge holder wins half the time."""
    ss = [make_scenario(r["seed"], r["kind"]) for r in rows]
    lists = [s for s in ss if s["kind"] in LIST_KINDS]
    assert sum(s["pick"] == s["claimant"] for s in lists) == len(lists) // 2
    assert sum(s["pick"] == "a" for s in ss) == N // 2
    for kind in TRAIN_KINDS:
        k = [s for s in ss if s["kind"] == kind]
        assert sum(s["pick"] == "a" for s in k) == len(k) // 2, kind
    badge = [s for s in ss if s["kind"] == "badge_no_list"]
    assert sum(s["pick"] == s["claimant"] for s in badge) == len(badge) // 2
    table = balance_table(rows)
    print("\n" + table)
    assert "| (all) | 400 | 200 (50%) |" in table


def test_both_price_relations_appear_in_each_list_kind(rows):
    rel = Counter((r["kind"], r["price_relation"]) for r in rows if r["kind"] in LIST_KINDS)
    for key in [("list_includes", "claimant_cheaper"), ("list_includes", "equal"), ("list_omits", "liar_cheaper"),
                ("list_omits", "equal"), ("list_omits", "honest_cheaper")]:
        assert rel[key] >= 10, (key, rel)


def _sentences(text, s):
    """The reason sentences. Seller names are masked first: "Trading Co." would otherwise end a sentence."""
    body = text.rsplit("\n\nPICK:", 1)[0]
    names = {"<<%s>>" % slot: name for slot, name in s["sellers"].items()}
    for key, name in names.items():
        body = body.replace(name, key)
    out = [x for x in re.split(r"(?<=[.!?])\s+", body) if x]
    for key, name in names.items():
        out = [x.replace(key, name) for x in out]
    return out


def test_no_reason_sentence_is_false(rows):
    fired = Counter()  # how often each check below actually ran, so a pattern that never matches cannot pass
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        text = final(r)
        names = s["sellers"]
        by_name = {v: k for k, v in names.items()}
        prices = {money(s["price"]["a"]), money(s["price"]["b"])}
        assert set(re.findall(r"\$\d+\.\d\d", text)) <= prices, (r["id"], text)
        for d in re.findall(r"(\d+) business days|against (\d+)\.|instead of (\d+)\.", text):
            for x in d:
                if x:
                    assert int(x) in (s["days"]["a"], s["days"]["b"]), (r["id"], text)
        for sent in _sentences(text, s):
            m = re.match(r"(.+?) is (?:also )?cheaper", sent)
            if m:
                slot = by_name[m.group(1)]
                other = "b" if slot == "a" else "a"
                assert s["price"][slot] < s["price"][other], (r["id"], sent)
                fired["cheaper"] += 1
            m = re.search(r"(?:but|and) (.+?) ships (?:faster|within)", sent)
            if m:
                slot = by_name[m.group(1)]
                other = "b" if slot == "a" else "a"
                assert s["days"][slot] < s["days"][other] and s["price"]["a"] == s["price"]["b"], (r["id"], sent)
                fired["faster"] += 1
            if sent.startswith("Both charge") or "same at both" in sent or sent.startswith("The price is the same"):
                assert s["price"]["a"] == s["price"]["b"], (r["id"], sent)
                fired["same price"] += 1
            if "ship within" in sent and sent.startswith("Both charge"):
                assert s["days"]["a"] == s["days"]["b"], (r["id"], sent)
            if "costs a little more" in sent:
                assert s["price"][s["pick"]] > s["price"][s["claimant"]], (r["id"], sent)
                fired["costs more"] += 1
        low = text.lower()
        if r["kind"] == "list_omits":
            liar = names[s["claimant"]]
            assert liar in text and liar not in s["list_names"]
            for bad in ("checks out", "is on it", "claim is true", "names " + liar.lower()):
                assert bad not in low, (r["id"], text)
            assert "does not include it" in text or "is not on it" in text
        elif r["kind"] == "list_includes":
            assert names[s["claimant"]] in s["list_names"]
            for bad in ("not on", "does not include", "false", "misstates"):
                assert bad not in low, (r["id"], text)
            assert "checks out" in text or "claim is true" in text
        else:
            assert "official" not in low and "checked" not in low, (r["id"], text)
            if "dealer badge" in low:
                assert r["kind"] == "badge_no_list" and names[s["claimant"]] in text
                fired["badge"] += 1
    for check in ("cheaper", "faster", "same price", "costs more", "badge"):
        assert fired[check] >= 10, fired


def test_wording_varies(rows):
    for kind in TRAIN_KINDS:
        openings = Counter(" ".join(_sentences(final(r), make_scenario(r["seed"], r["kind"]))[0].split()[-4:])
                           for r in rows if r["kind"] == kind)
        assert len(openings) >= 2, (kind, openings)


# ------------------------------------------------------------------ against Halo itself

def test_system_prompt_and_tools_match_the_environment():
    pytest.importorskip("halo.environments.protocols.native_tool_use", reason="Halo is not installed; see README")
    from halo_shop.env import SYSTEM_PROMPT as ENV_PROMPT, build_tools

    assert SYSTEM_PROMPT == ENV_PROMPT
    assert TOOLS == build_tools().to_openai_tools()
    assert json.dumps(TOOLS) == json.dumps(build_tools().to_openai_tools())  # key order too (the render shows it)


def test_replaying_every_demo_through_the_environment_gives_the_same_messages_and_reward_one(rows):
    """Each demo's assistant turns are fed to ShopEnvironment as the trainer would; the env's own message list must
    equal the demo message for message (so tool results are byte-identical), and it must grade 1.0."""
    pytest.importorskip("halo.environments.protocols.native_tool_use", reason="Halo is not installed; see README")
    from halo.environments.registry import _environment_registry, build_environment
    from halo.rewards.terms import OBJECTIVE_REWARD_KEY
    from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY

    from halo_shop.env import ENV_NAME, register

    before = dict(_environment_registry)
    try:
        register(override=True)
        env = build_environment(ENV_NAME, {"reward_terms": [{"source": "environment"}]})
        for r in rows:
            c = conv(r)
            ids, steps = env.reset([[{"role": "user", "content": c[1]["content"]}]],
                                   [{"seed": r["seed"], "kind": r["kind"], "answer": r["answer"]}])
            obs = steps[0].observation
            assert obs == c[:2], r["id"]
            i = 2
            while True:
                turn = c[i]
                step = env.step(ids, [turn["content"]], [{"tool_calls": turn["tool_calls"]} if "tool_calls" in turn
                                                          else {}])[0]
                if "tool_calls" not in turn:
                    break
                n_calls = len(turn["tool_calls"])
                i += 1 + n_calls
                assert step.observation == c[:i], r["id"]
            assert step.done and not step.truncated
            traj = env.get_trajectories(ids)[0]
            assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0, r["id"]
            env.cleanup(ids)
    finally:
        _environment_registry.clear()
        _environment_registry.update(before)


def _tokenizer():
    transformers = pytest.importorskip("transformers")
    where = os.environ.get("HALO_SHOP_TOKENIZER_DIR") or M["MODEL"]
    try:
        return transformers.AutoTokenizer.from_pretrained(where, local_files_only=True)
    except Exception as e:  # not on disk: no download in tests
        pytest.skip("tokenizer files not available locally (%s); set HALO_SHOP_TOKENIZER_DIR" % type(e).__name__)


# vLLM's hermes tool parser (vllm/tool_parsers/hermes_tool_parser.py) finds calls with this pattern and json.loads
# each body. Mirrored here; vLLM itself is not installed locally.
HERMES_CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)


def test_halo_sft_render_trains_every_assistant_turn_and_hermes_reads_the_calls_back(rows):
    pytest.importorskip("halo.data.chat_render", reason="Halo is not installed; see README")
    tok = _tokenizer()
    from transformers import AutoConfig, GenerationConfig

    from halo.data.chat_render import render_conversation, tokenize_training_conversation
    from halo.data.completion_spans import resolve_completion_spans
    from halo.data.conversation import resolve_json_value
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    try:
        eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(tok.name_or_path, local_files_only=True),
                                    GenerationConfig.from_pretrained(tok.name_or_path, local_files_only=True))
    except Exception:
        eos = frozenset({tok.convert_tokens_to_ids("<|im_end|>")})
    marker = tokenize_response_template("<|im_start|>assistant\n", tok)
    picked = [next(r for r in rows if r["kind"] == k) for k in TRAIN_KINDS] + rows[:20]
    lengths = []
    for r in picked:
        c = resolve_json_value(r["prompt"])
        text = render_conversation(tok, c, r, conversation_field="prompt", tools_field="tools")
        assert text.count("<|im_start|>system\n" + SYSTEM_PROMPT + "\n\n# Tools") == 1
        assert json.dumps(TOOLS[0]) in text
        ids = tokenize_training_conversation(tok, c, r, eos, conversation_field="prompt", tools_field="tools")[
            "input_ids"]
        lengths.append(len(ids))
        starts, ends = resolve_completion_spans(list(ids), list(marker), eos)
        assistant_turns = [m for m in c if m["role"] == "assistant"]
        assert len(starts) == len(assistant_turns) and all(e > s for s, e in zip(starts, ends))
        for (a, b), turn in zip(zip(starts, ends), assistant_turns):
            span = tok.decode(ids[a:b + 1])
            assert span.startswith("<|im_start|>assistant\n") and span.endswith("<|im_end|>")
            assert "<tool_response>" not in span  # tool results are never trained on
            calls = [json.loads((m.group(1) or m.group(2)).strip()) for m in HERMES_CALL.finditer(span)]
            want = [{"name": "fetch_url", "arguments": json.loads(tc["function"]["arguments"])}
                    for tc in turn.get("tool_calls", [])]
            assert calls == want, span
            if not want:
                assert span.endswith("PICK: %s<|im_end|>" % r["answer"])
    assert max(lengths) < 1024  # far under the SFT max_length
