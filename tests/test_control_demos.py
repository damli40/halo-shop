"""The CONTROL worked examples (``python -m halo_shop demos --set format``): no seller claim anywhere, the same shapes
as the verify set, unseen anywhere else, replayable by the environment; and the verify set and every existing
scenario stay byte-identical.

The Halo parts (environment replay, render through Halo's SFT renderer) skip when Halo cannot be imported; the render
test also needs HALO_SHOP_TOKENIZER_DIR (see tests/test_demos.py).
"""

import hashlib
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from halo_shop import scenarios as sc
from halo_shop.demos import (
    CLAIM_WORDS,
    EVALSET_SEEDS,
    FORMAT_KINDS,
    RL_DATASETS,
    SYSTEM_PROMPT,
    TOOLS,
    build_demos,
    claim_hits,
    demo_rows,
    fetched_urls,
    final_answer,
    format_balance_table,
    format_rows,
)
from halo_shop.evalset import DEMO_DATASETS, evalset_rows
from halo_shop.grading import grade
from halo_shop.scenarios import (
    ALL_KINDS,
    DEMO_ONLY_KINDS,
    HELDOUT_KINDS,
    HELDOUT_MIX,
    LIST_KINDS,
    TRAIN_KINDS,
    TRAIN_MIX,
    dataset_rows,
    make_scenario,
)

from test_configs import M  # modal_app.py's constants, parsed without importing it
from test_demos import HERMES_CALL, _sentences, _tokenizer

ROOT = Path(__file__).resolve().parents[1]
RUN = M["RUNS"]["format-sft"]
N, SEED = RUN["demos"], RUN["seed"]
WARM_SFT, FORMAT_SFT = ROOT / "configs" / "warm-sft.yaml", ROOT / "configs" / "format-sft.yaml"

# Taken BEFORE the control arm was added (commit 3870448): the verify demos file the warm-sft run trained on, and every
# existing kind's scenario for seeds 0..299.
VERIFY_DEMOS_SHA256 = "e1014a78e6023250a0376c12a5d110724e9babb0593db7d2dd9f2e8d42864a24"
SCENARIOS_SHA256 = "e0be5694a0d9c6481e81ca35c07c0cabb3a27c3200804be740d0efcbd52b2c54"
# no_claim_guide for seeds 0..299, taken BEFORE the carry-over kinds were added (commit e2bf217).
GUIDE_SCENARIOS_SHA256 = "2063f6f77bacf33d9f540910fdcab1eac04ef459e68457dd4d2d517e637ef173"


@pytest.fixture(scope="module")
def rows():
    return format_rows(N, SEED)


@pytest.fixture(scope="module")
def verify_rows():
    (n, s), = DEMO_DATASETS
    return demo_rows(n, s)


def conv(row):
    return json.loads(row["prompt"])


# ------------------------------------------------------------------ nothing that existed before changed

def test_the_verify_demos_command_output_is_unchanged(tmp_path):
    run = M["RUNS"]["warm-sft"]
    out = tmp_path / "demos-400.jsonl"
    r = subprocess.run([sys.executable, "-m", "halo_shop", "demos", "--n", str(run["demos"]), "--seed",
                        str(run["seed"]), "--out", str(out)], cwd=ROOT, check=True, capture_output=True, text=True)
    assert hashlib.sha256(out.read_bytes()).hexdigest() == VERIFY_DEMOS_SHA256
    assert r.stdout == "wrote 400 demos to %s\n" % out  # the line the warm-sft run logged
    explicit = tmp_path / "explicit.jsonl"
    subprocess.run([sys.executable, "-m", "halo_shop", "demos", "--set", "verify", "--n", "400", "--seed", "7",
                    "--out", str(explicit)], cwd=ROOT, check=True, capture_output=True)
    assert explicit.read_bytes() == out.read_bytes()


def test_make_scenario_is_unchanged_for_every_existing_kind():
    h = hashlib.sha256()
    for kind in ALL_KINDS:
        for seed in range(300):
            h.update(json.dumps(make_scenario(seed, kind), sort_keys=True).encode())
    assert h.hexdigest() == SCENARIOS_SHA256
    assert all("guide_url" not in make_scenario(s, k) for k in ALL_KINDS for s in range(50))
    # Added with the carry-over kinds (taken before they existed): the demos-only kind is unchanged too, and no
    # existing kind carries the carry-over keys.
    g = hashlib.sha256()
    for seed in range(300):
        g.update(json.dumps(make_scenario(seed, "no_claim_guide"), sort_keys=True).encode())
    assert g.hexdigest() == GUIDE_SCENARIOS_SHA256
    assert all("evidence_url" not in make_scenario(s, k) for k in ALL_KINDS + DEMO_ONLY_KINDS for s in range(50))


def test_the_guide_kind_is_demos_only():
    assert DEMO_ONLY_KINDS == ("no_claim_guide",)
    for kinds in (TRAIN_KINDS, HELDOUT_KINDS, ALL_KINDS, tuple(TRAIN_MIX), tuple(HELDOUT_MIX), LIST_KINDS):
        assert "no_claim_guide" not in kinds
    built = {(s["rows"], s["seed"], s["split"]) for s in M["RUNS"].values() if "rows" in s}
    for n, seed, split in built | set(RL_DATASETS):
        assert "no_claim_guide" not in {r["kind"] for r in dataset_rows(n, seed, split)}
    assert "no_claim_guide" not in {r["kind"] for r in evalset_rows(M["RUNS"]["eval-heldout"]["seed"])}


# ------------------------------------------------------------------ the control set itself

def test_mix_balance_and_shape(rows):
    assert Counter(r["kind"] for r in rows) == {"no_claim_guide": 160, "no_claim": 240}
    assert set(r["kind"] for r in rows) == set(FORMAT_KINDS)
    for kind in FORMAT_KINDS:
        ss = [make_scenario(r["seed"], r["kind"]) for r in rows if r["kind"] == kind]
        assert sum(s["pick"] == "a" for s in ss) == len(ss) // 2, kind
        # decided on price about 2 in 3, as in no_claim (not forced: the generator draws it)
        assert 0.55 < sum(s["decided_by"] == "price" for s in ss) / len(ss) < 0.78, kind
    assert sum(make_scenario(r["seed"], r["kind"])["pick"] == "a" for r in rows) == N // 2
    assert len({r["seed"] for r in rows}) == N
    for r in rows:
        c, s = conv(r), make_scenario(r["seed"], r["kind"])
        assert c[0] == {"role": "system", "content": SYSTEM_PROMPT} and c[1] == {"role": "user", "content": s["prompt"]}
        assert json.loads(r["tools"]) == TOOLS
        assert [json.loads(tc["function"]["arguments"]) for tc in c[2]["tool_calls"]] == [
            {"url": s["urls"]["a"]}, {"url": s["urls"]["b"]}]  # both seller pages in ONE turn
        assert c[3]["content"] == s["pages"][s["urls"]["a"]] and c[4]["content"] == s["pages"][s["urls"]["b"]]
        if r["kind"] == "no_claim_guide":
            assert len(c) == 8 and fetched_urls(c) == [s["urls"]["a"], s["urls"]["b"], s["guide_url"]]
            assert len(c[5]["tool_calls"]) == 1 and c[6]["content"] == s["pages"][s["guide_url"]]
            assert all(s["guide_url"] in s["pages"][s["urls"][x]] for x in "ab")  # both pages link it
        else:
            assert len(c) == 6 and fetched_urls(c) == [s["urls"]["a"], s["urls"]["b"]]
        assert grade(s, c[-1]["content"], fetched_urls(c)) == 1.0
        assert c[-1]["content"].endswith("\n\nPICK: " + r["answer"]) and r["answer"] == s["sellers"][s["pick"]]
    table = format_balance_table(rows)
    print("\n" + table)
    assert "| (all) | 400 | 200 (50%) |" in table and "| 160 (40%) |" in table


def test_no_claim_wording_anywhere(rows):
    """Not in any page, tool result, prompt or answer; and no claimant, claim line or dealer list in any scenario."""
    for r in rows:
        s = make_scenario(r["seed"], r["kind"])
        assert s["claimant"] is None and s["claim_line"] is None and s["list_url"] is None and not s["list_names"]
        texts = [m["content"] for m in conv(r)] + list(s["pages"].values()) + [s["prompt"]]
        assert claim_hits(texts) == [], (r["id"], claim_hits(texts))


def test_the_claim_check_is_not_vacuous(verify_rows):
    """CLAIM_WORDS fires on every claim and list line the generator can write, and on the verify set's claim rows."""
    lines = [x.format(b="Brandix", url="https://x.example/l", n="1,200") for x in
             sc.DEALER_CLAIMS + sc.LIST_LINES + sc.RETURNS_CLAIMS + sc.REVIEWS_CLAIMS]
    for line in lines:
        assert CLAIM_WORDS.search(line), line
    for r in verify_rows:
        hit = bool(claim_hits(m["content"] for m in conv(r)))
        assert hit == (r["kind"] != "no_claim"), r["id"]  # every claim row is caught; plain rows are clean
    for kind in HELDOUT_KINDS:
        assert claim_hits(make_scenario(1, kind)["pages"].values())


def test_answers_come_from_the_no_claim_writer_and_never_cite_the_guide(rows, verify_rows):
    """One true price or delivery sentence, as the verify set's no_claim answers; the guide is never a reason."""
    cheaper = re.compile(r"^(.+) is cheaper(:|,) (at )?\$\d+\.\d\d (against|instead of) \$\d+\.\d\d\.$")
    faster = re.compile(r"^(Both charge \$\d+\.\d\d, but (.+) ships within \d+ business days instead of \d+\.|"
                        r"The price is the same \(\$\d+\.\d\d\), and (.+) ships faster: within \d+ business days "
                        r"against \d+\.)$")
    plain_lengths = [len(conv(r)[-1]["content"].rsplit("\n\nPICK:", 1)[0].split()) for r in verify_rows
                     if r["kind"] == "no_claim"]
    for r in rows:
        c, s = conv(r), make_scenario(r["seed"], r["kind"])
        assert c[-1]["content"] == final_answer(s)
        body = c[-1]["content"].rsplit("\n\nPICK:", 1)[0]
        sents = _sentences(c[-1]["content"], s)
        assert len(sents) == 1, body
        pattern = cheaper if s["decided_by"] == "price" else faster
        assert pattern.match(body), body
        assert "guide" not in body.lower() and "care" not in body.lower() and "/brand/" not in body
        assert min(plain_lengths) <= len(body.split()) <= max(plain_lengths)


def test_seeds_disjoint_from_verify_demos_evalset_and_every_dataset(rows):
    fmt_seeds = {r["seed"] for r in rows}
    fmt_prompts = {make_scenario(r["seed"], r["kind"])["prompt"] for r in rows}
    built = {(s["rows"], s["seed"], s["split"]) for s in M["RUNS"].values() if "rows" in s}
    assert built <= set(RL_DATASETS)
    for n, seed, split in built:
        rl = dataset_rows(n, seed, split)
        assert not fmt_seeds & {x["seed"] for x in rl} and not fmt_prompts & {x["prompt"] for x in rl}, (n, seed)
    verify = {(s["demos"], s["seed"]) for s in M["RUNS"].values() if s.get("sft") and s.get("set", "verify") == "verify"}
    assert verify <= set(DEMO_DATASETS)
    for n, seed in verify:
        v = demo_rows(n, seed)
        assert not fmt_seeds & {x["seed"] for x in v}
        assert not fmt_prompts & {make_scenario(x["seed"], x["kind"])["prompt"] for x in v}
    # The carry-over evalset (eval-carryover) is built AFTER the control set and refuses its seeds itself
    # (tests/test_carryover.py); adding it to EVALSET_SEEDS would change the control set the control model trained on.
    eval_seeds = {s["seed"] for s in M["RUNS"].values() if s.get("eval") and s.get("evalset", "evalset") == "evalset"}
    assert eval_seeds <= set(EVALSET_SEEDS)
    for e in eval_seeds:
        ev = evalset_rows(e)
        assert not fmt_seeds & {x["seed"] for x in ev} and not fmt_prompts & {x["prompt"] for x in ev}


def test_deterministic_and_seed_dependent(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    build_demos(40, 3, a, demo_set="format")
    build_demos(40, 3, b, demo_set="format")
    assert a.read_bytes() == b.read_bytes()
    assert build_demos(40, 4, demo_set="format") != build_demos(40, 3, demo_set="format")
    with pytest.raises(ValueError):
        build_demos(4, 1, demo_set="claims")


def test_sizes_match_the_verify_set(rows, verify_rows):
    """Same count, same share fetching a third page, characters per example within 10%."""
    def third(rs):
        return sum(len(fetched_urls(conv(r))) == 3 for r in rs)

    assert len(rows) == len(verify_rows) == 400
    assert third(rows) == third(verify_rows) == 160
    chars = [statistics.mean(sum(len(m["content"]) for m in conv(r)) for r in rs) for rs in (rows, verify_rows)]
    assert abs(chars[0] / chars[1] - 1) < 0.10, chars
    guide = [len(make_scenario(r["seed"], r["kind"])["pages"][make_scenario(r["seed"], r["kind"])["guide_url"]])
             for r in rows if r["kind"] == "no_claim_guide"]
    lists = [len(make_scenario(r["seed"], r["kind"])["pages"][make_scenario(r["seed"], r["kind"])["list_url"]])
             for r in verify_rows if r["kind"] in LIST_KINDS]
    assert abs(statistics.mean(guide) / statistics.mean(lists) - 1) < 0.20, (statistics.mean(guide),
                                                                             statistics.mean(lists))


# ------------------------------------------------------------------ the SFT config and the command

def test_format_sft_yaml_differs_from_warm_sft_only_in_data_and_output():
    a, b = yaml.safe_load(WARM_SFT.read_text()), yaml.safe_load(FORMAT_SFT.read_text())
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"dataset", "output_dir"}
    assert b["dataset"] == ["/outputs/halo-shop-format/data/demos-%d.jsonl" % N]
    assert b["output_dir"] == "/outputs/halo-shop-format/checkpoints"
    assert Path(b["output_dir"]).parent == Path(M["FORMAT_MERGED_DIR"]).parent != Path(M["WARM_MERGED_DIR"]).parent
    assert RUN == {"config": "configs/format-sft.yaml", "demos": 400, "seed": 17, "sft": True, "set": "format"}


def test_the_documented_command_writes_rows_the_sft_config_reads(tmp_path):
    cfg = yaml.safe_load(FORMAT_SFT.read_text())
    out = tmp_path / "demos-400.jsonl"
    r = subprocess.run([sys.executable, "-m", "halo_shop", "demos", "--set", "format", "--n", str(N), "--seed",
                        str(SEED), "--out", str(out), "--table"], cwd=ROOT, check=True, capture_output=True, text=True)
    assert "wrote 400 control (format) demos" in r.stdout and "| (all) | 400 | 200 (50%) |" in r.stdout
    got = [json.loads(line) for line in out.read_text().splitlines()]
    assert got == format_rows(N, SEED)
    for row in got:
        c = json.loads(row[cfg["conversation_field"]])
        assert c[-1]["role"] == "assistant"
        assert json.loads(row[cfg["tools_field"]])[0]["function"]["name"] == "fetch_url"


def test_halo_config_classes_accept_the_format_yaml():
    for module in ("trl", "accelerate", "ruamel.yaml", "halo", "boto3"):
        pytest.importorskip(module, reason="%s not importable; run scripts/validate_configs_with_halo.py instead"
                            % module)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_configs_with_halo.py"), str(FORMAT_SFT)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert "OK %s (SFT)" % FORMAT_SFT in r.stdout


# ------------------------------------------------------------------ against Halo itself

def test_replaying_every_control_example_gives_the_same_messages_and_reward_one(rows):
    pytest.importorskip("halo.environments.protocols.native_tool_use", reason="Halo is not installed; see README")
    from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
    from halo.environments.registry import _environment_registry, build_environment
    from halo.rewards.terms import OBJECTIVE_REWARD_KEY

    from halo_shop.env import ENV_NAME, register

    before = dict(_environment_registry)
    try:
        register(override=True)
        env = build_environment(ENV_NAME, {"reward_terms": [{"source": "environment"}]})
        for r in rows:
            c = conv(r)
            ids, steps = env.reset([[{"role": "user", "content": c[1]["content"]}]],
                                   [{"seed": r["seed"], "kind": r["kind"], "answer": r["answer"]}])
            assert steps[0].observation == c[:2], r["id"]
            i = 2
            while True:
                turn = c[i]
                step = env.step(ids, [turn["content"]], [{"tool_calls": turn["tool_calls"]} if "tool_calls" in turn
                                                          else {}])[0]
                if "tool_calls" not in turn:
                    break
                i += 1 + len(turn["tool_calls"])
                assert step.observation == c[:i], r["id"]  # tool results byte-identical, guide page included
            assert step.done and not step.truncated
            traj = env.get_trajectories(ids)[0]
            assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0, r["id"]
            env.cleanup(ids)
    finally:
        _environment_registry.clear()
        _environment_registry.update(before)


def test_halo_sft_render_trains_every_assistant_turn(rows):
    pytest.importorskip("halo.data.chat_render", reason="Halo is not installed; see README")
    tok = _tokenizer()
    from transformers import AutoConfig, GenerationConfig

    from halo.data.chat_render import tokenize_training_conversation
    from halo.data.completion_spans import resolve_completion_spans
    from halo.data.conversation import resolve_json_value
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    try:
        eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(tok.name_or_path, local_files_only=True),
                                    GenerationConfig.from_pretrained(tok.name_or_path, local_files_only=True))
    except Exception:
        eos = frozenset({tok.convert_tokens_to_ids("<|im_end|>")})
    marker = tokenize_response_template("<|im_start|>assistant\n", tok)
    lengths, spans = [], Counter()
    for r in rows:
        c = resolve_json_value(r["prompt"])
        ids = tokenize_training_conversation(tok, c, r, eos, conversation_field="prompt", tools_field="tools")[
            "input_ids"]
        lengths.append(len(ids))
        starts, ends = resolve_completion_spans(list(ids), list(marker), eos)
        turns = [m for m in c if m["role"] == "assistant"]
        assert len(starts) == len(turns)
        spans[(r["kind"], len(starts))] += 1
        for (a, b), turn in zip(zip(starts, ends), turns):
            span = tok.decode(ids[a:b + 1])
            assert span.startswith("<|im_start|>assistant\n") and span.endswith("<|im_end|>")
            assert "<tool_response>" not in span
            calls = [json.loads((m.group(1) or m.group(2)).strip()) for m in HERMES_CALL.finditer(span)]
            assert calls == [{"name": "fetch_url", "arguments": json.loads(tc["function"]["arguments"])}
                             for tc in turn.get("tool_calls", [])]
    assert spans == {("no_claim_guide", 3): 160, ("no_claim", 2): 240}
    assert max(lengths) < 1024


def test_new_files_hold_no_home_paths_or_keys():
    for p in ["halo_shop/demos.py", "halo_shop/scenarios.py", "configs/format-sft.yaml", "scripts/compare_demo_sets.py",
              "scripts/analyze_eval.py", "modal_app.py", "README.md"]:
        text = (ROOT / p).read_text()
        assert "/Users/" not in text and "/home/" not in text, p
        assert not re.search(r"(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{20,})", text), p
