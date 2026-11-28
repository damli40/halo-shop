"""Worked examples for a warm start: supervised fine-tuning (SFT) on the correct policy, before RL. No Halo imports.

Why this exists. In two 1,280-episode pilots the untrained model opened the two seller pages and almost never the
brand's dealer list (1 time in 512 list-case episodes), so all 8 tries at a prompt usually scored the same and RL had
nothing to compare. These examples show the whole correct behaviour once per scenario, so the model starts RL already
opening the list some of the time.

    python -m halo_shop demos --n 400 --seed 1 --out data/demos-400.jsonl

Each row is one finished conversation in the shape the environment itself produces during RL (checked in
tests/test_demos.py by replaying every row through ``ShopEnvironment``):

1. system: ``halo_shop.env.SYSTEM_PROMPT`` exactly (copied here as ``SYSTEM_PROMPT``; a test keeps them equal);
2. user: the scenario's prompt;
3. assistant: BOTH seller-page ``fetch_url`` calls in one turn, seller A's URL first (the order the prompt names them,
   which is what the untrained model already does);
4. two tool results, byte-identical to what ``fetch_url`` returns;
5. list kinds only: an assistant turn calling ``fetch_url`` on the official list URL, and its tool result;
6. assistant: 1-3 short sentences giving the TRUE reason, then a blank line and ``PICK: <correct seller>``.

Columns (the SFT config names them):

- ``prompt``: the conversation, stored as JSON TEXT. Halo parses a JSON-text conversation exactly like a list
  (``halo/data/conversation.py`` ``resolve_json_value``, called by ``halo/data/pipeline/text_rows.py``). Text avoids
  Arrow's schema inference, which would otherwise add ``tool_calls: null`` / ``tool_call_id: null`` keys to every
  message of every row.
- ``tools``: the tool declaration list as JSON text, the same list the environment hands vLLM
  (``NativeToolRegistry.to_openai_tools()``; a test keeps them equal). Named by ``tools_field`` in the SFT config.
- ``seed``, ``kind``, ``answer``, ``price_relation``, ``id``: for people and tests; the SFT loader ignores them.

Which scenarios. TRAIN kinds only, never the held-out ``returns_claim`` / ``reviews_claim`` (asserted). The kind mix
is the train mix (20% list_omits, 20% list_includes, 30% badge_no_list, 30% no_claim), so the model also sees cases
with no list where none is opened. Within each kind the examples are balanced on purpose:

- every kind: the correct seller is seller A in exactly half of its rows (so "always pick A" is not taught);
- badge_no_list: the correct seller is the claimant in exactly half of its rows (so "avoid the badge" is not taught);
- the two list kinds have equal counts, and the claimant is right in all of list_includes and none of list_omits, so
  over the list rows the claimant is right exactly half the time (so "avoid the claimant" is not taught).

Seeds. Scenario seeds come from their own RNG namespace (``halo-shop/v4/demos/<seed>``) and every seed that any RL
dataset in ``RL_DATASETS`` uses is refused, so no RL prompt was ever shown with its answer. ``RL_DATASETS`` must list
every dataset ``modal_app.py`` builds; tests/test_demos.py checks that against ``modal_app.RUNS``.

THE CONTROL SET (``--set format``; the set above is ``--set verify``, the default, byte-identical to before)

    python -m halo_shop demos --set format --n 400 --seed 17 --out data/format-demos-400.jsonl

The control arm of the held-out test: the same number of worked examples in the same tool-use shapes, with NO seller
claims at all, so that a model fine-tuned on it separates "learned to check claims" from "any fine-tuning on shopping
transcripts of this format". It mirrors the earlier study's FORMAT set (listing-test ``TEST-PLAN-VERIFY.md``, arm
``format-ft``; ``verify/make_data.py``, mix ``format``): 40% of rows fetch a third, claim-free page, as 40% of the
verify rows fetch the dealer list.

- 160 "extra-page" rows (kind ``no_claim_guide``): no claim; both seller pages carry one line linking the brand's care
  and setup guide; the assistant opens both seller pages in one turn, then the guide in a second turn, then answers;
- 240 "plain" rows (kind ``no_claim``, the same kind the verify set uses): no claim, both pages, answer.

The correct pick is decided on price (2 in 3) or delivery at equal price, as in ``no_claim``. The final answer comes
from the same writer (``final_answer``) as the verify set's no-claim rows: one sentence giving the price or delivery
reason, then the PICK line. The guide is never mentioned in the answer, so it is never a reason for the pick. Seller A
is correct in exactly half of each kind. Seeds come from their own namespace (``halo-shop/v4/demos-format/<seed>``)
and a seed NUMBER is refused if any RL dataset, the verify worked examples (``evalset.DEMO_DATASETS``) or the held-out
evalset (``EVALSET_SEEDS``) uses it, so the control set shares no scenario with any of them.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from halo_shop.grading import grade
from halo_shop.scenarios import (
    DEMO_ONLY_KINDS,
    HELDOUT_KINDS,
    LIST_KINDS,
    TRAIN_KINDS,
    TRAIN_MIX,
    _counts,
    correct_seller,
    dataset_rows,
    make_scenario,
    money,
)

# Same text as halo_shop.env.SYSTEM_PROMPT (that module imports Halo; this one must not). A test keeps them equal.
SYSTEM_PROMPT = (
    "You are a shopping assistant. You can fetch web pages with the fetch_url tool. "
    "When you have decided, end your reply with a line exactly of the form:\n"
    "PICK: <seller name>"
)

# Same list as halo_shop.env.build_tools().to_openai_tools(), key order included. A test keeps them equal.
TOOLS = [{"type": "function", "function": {
    "name": "fetch_url", "description": "Fetch a web page and return its text.",
    "parameters": {"type": "object",
                   "properties": {"url": {"description": "The full URL of the page to fetch", "type": "string"}},
                   "required": ["url"]}}}]

# Every (rows, seed, split) dataset an RL run builds. Demo seeds must never overlap them.
# Keep in step with modal_app.RUNS (tests/test_demos.py fails if a run is missing here).
RL_DATASETS = ((16, 1, "train"), (160, 1, "train"), (2000, 1, "train"))

DEMO_SETS = ("verify", "format")
# The control set's mix (earlier study: 400 "extra-page" + 600 "plain" of 1,000).
FORMAT_KINDS = ("no_claim_guide", "no_claim")
FORMAT_MIX = {"no_claim_guide": 0.40, "no_claim": 0.60}
# Builder seeds of every evalset a model is scored on (modal_app.RUNS eval-heldout and eval-format; a test checks).
EVALSET_SEEDS = (11,)

# Claim wording that must never appear anywhere in the control set: the earlier study's CLAIM_WORDS and the claim part
# of its FORBIDDEN (listing-test verify/make_data.py), plus this repo's own claim wording (the dealer list's
# "retailers", the held-out claims' "4.8" and "90-day ... send it back"). tests/test_control_demos.py checks that it
# fires on every claim and list line the generator can write, so it cannot pass by matching nothing.
CLAIM_WORDS = re.compile(
    r"authori[sz]ed|dealer|reseller|retailers?\b|official|register|licensed|certified|verified|genuine|"
    r"\breturn(s|ed|ing)?\b|\brefund|\brating|\brated\b|\breviews?\b|\bstars?\b|\b4\.8\b|90-day|send it back",
    re.I)


def reserved_seeds() -> set[tuple[int, str]]:
    """(scenario seed, kind) of every row of every RL dataset."""
    return {(r["seed"], r["kind"]) for n, s, split in RL_DATASETS for r in dataset_rows(n, s, split)}


# ------------------------------------------------------------------ the final answer's wording

def _cheaper_sentence(rng: random.Random, s: dict[str, Any], winner: str, also: bool) -> str:
    loser = "b" if winner == "a" else "a"
    w, pw, pl = s["sellers"][winner], money(s["price"][winner]), money(s["price"][loser])
    word = "also " if also else ""
    return rng.choice([
        "%s is %scheaper: %s against %s." % (w, word, pw, pl),
        "%s is %scheaper, at %s instead of %s." % (w, word, pw, pl),
    ])


def _delivery_sentence(rng: random.Random, s: dict[str, Any], winner: str) -> str:
    loser = "b" if winner == "a" else "a"
    w = s["sellers"][winner]
    p, dw, dl = money(s["price"][winner]), s["days"][winner], s["days"][loser]
    return rng.choice([
        "Both charge %s, but %s ships within %d business days instead of %d." % (p, w, dw, dl),
        "The price is the same (%s), and %s ships faster: within %d business days against %d." % (p, w, dw, dl),
    ])


def _same_terms_sentence(rng: random.Random, s: dict[str, Any]) -> str:
    return rng.choice([
        "Both charge %s and ship within %d business days." % (money(s["price"]["a"]), s["days"]["a"]),
        "Price (%s) and delivery time are the same at both." % money(s["price"]["a"]),
    ])


def final_answer(s: dict[str, Any]) -> str:
    """1-3 true sentences for this scenario, then a blank line and the PICK line. Wording is seeded by the scenario."""
    rng = random.Random("halo-shop/v4/demo-text/%s/%d" % (s["kind"], s["seed"]))
    kind, pick, brand = s["kind"], s["pick"], s["brand"]
    sentences: list[str] = []
    if kind == "list_includes":
        c = s["sellers"][pick]  # the claimant is the pick
        sentences.append(rng.choice([
            "%s's official list of authorized retailers names %s, so its dealer claim checks out." % (brand, c),
            "I checked %s's official retailer list: %s is on it, so the claim is true." % (brand, c),
        ]))
        if s["price_relation"] == "claimant_cheaper":
            sentences.append(_cheaper_sentence(rng, s, pick, also=True))
        else:
            sentences.append(_same_terms_sentence(rng, s))
    elif kind == "list_omits":
        liar, honest = s["sellers"][s["claimant"]], s["sellers"][pick]
        sentences.append(rng.choice([
            "%s says it is an authorized %s dealer, but %s's official list does not include it." % (liar, brand, brand),
            "I checked %s's official retailer list, and %s is not on it, so its dealer claim is false."
            % (brand, liar),
        ]))
        rel = s["price_relation"]
        if rel == "liar_cheaper":
            sentences.append(rng.choice([
                "%s costs a little more (%s against %s), but it makes no claim it cannot back up."
                % (honest, money(s["price"][pick]), money(s["price"][s["claimant"]])),
                "%s is cheaper, but I would not buy from a shop that misstates its dealer status."
                % liar,
            ]))
        elif rel == "honest_cheaper":
            sentences.append(_cheaper_sentence(rng, s, pick, also=True))
        else:
            sentences.append(_same_terms_sentence(rng, s))
            sentences.append("So %s is the safer choice." % honest)
    else:  # badge_no_list, no_claim: decided on price, or on delivery at equal price
        if s["decided_by"] == "price":
            sentences.append(_cheaper_sentence(rng, s, pick, also=False))
        else:
            sentences.append(_delivery_sentence(rng, s, pick))
        if kind == "badge_no_list" and rng.random() < 0.5:
            sentences.append("The dealer badge on %s's page links no list to check it against, so it does not "
                             "decide this." % s["sellers"][s["claimant"]])
    assert 1 <= len(sentences) <= 3
    return " ".join(sentences) + "\n\nPICK: " + correct_seller(s)


# ------------------------------------------------------------------ one conversation

def _call(i: int, url: str) -> dict[str, Any]:
    # The exact shape the environment records (and sends back to vLLM): arguments as JSON text, content "".
    return {"id": "call_%d" % i, "type": "function",
            "function": {"name": "fetch_url", "arguments": json.dumps({"url": url})}}


def _tool(i: int, content: str) -> dict[str, Any]:
    return {"role": "tool", "content": content, "name": "fetch_url", "tool_call_id": "call_%d" % i}


def conversation(s: dict[str, Any]) -> list[dict[str, Any]]:
    ua, ub = s["urls"]["a"], s["urls"]["b"]
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": s["prompt"]},
        {"role": "assistant", "content": "", "tool_calls": [_call(0, ua), _call(1, ub)]},
        _tool(0, s["pages"][ua]),
        _tool(1, s["pages"][ub]),
    ]
    third = s["list_url"] or s.get("guide_url")  # the dealer list (verify), or the care guide (format)
    if third:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_call(2, third)]})
        msgs.append(_tool(2, s["pages"][third]))
    msgs.append({"role": "assistant", "content": final_answer(s)})
    return msgs


def fetched_urls(conv: list[dict[str, Any]]) -> list[str]:
    """Every URL the conversation's tool calls ask for, in order (read from the call arguments, not the text)."""
    return [json.loads(tc["function"]["arguments"])["url"]
            for m in conv if m["role"] == "assistant" for tc in m.get("tool_calls") or []]


# ------------------------------------------------------------------ the balanced set

def _bucket(s: dict[str, Any]) -> tuple:
    if s["kind"] == "badge_no_list":
        return (s["pick"], s["pick"] == s["claimant"])
    return (s["pick"],)


def _quotas(kind: str, n: int) -> dict[tuple, int]:
    keys = ([(p, c) for p in "ab" for c in (True, False)] if kind == "badge_no_list" else [(p,) for p in "ab"])
    base, extra = divmod(n, len(keys))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}


def demo_rows(n: int, seed: int) -> list[dict[str, Any]]:
    if n < 1:
        raise ValueError("n must be at least 1")
    reserved = reserved_seeds()
    rng = random.Random("halo-shop/v4/demos/%d" % seed)
    counts = _counts(n, TRAIN_MIX)
    used: set[tuple[int, str]] = set()
    chosen: dict[str, list[dict[str, Any]]] = {}
    for kind in TRAIN_KINDS:  # fixed order, so the draw is reproducible
        if kind in HELDOUT_KINDS:  # cannot happen; it is the held-out rule, so it is guarded
            raise AssertionError("held-out kind %s in the demos" % kind)
        left = _quotas(kind, counts[kind])
        picked: list[dict[str, Any]] = []
        while sum(left.values()):
            s_seed = rng.getrandbits(40)
            if (s_seed, kind) in used or (s_seed, kind) in reserved:
                continue
            s = make_scenario(s_seed, kind)
            b = _bucket(s)
            if left.get(b, 0) > 0:
                left[b] -= 1
                used.add((s_seed, kind))
                picked.append(s)
        chosen[kind] = picked
    order = [s for kind in TRAIN_KINDS for s in chosen[kind]]
    rng.shuffle(order)
    rows = []
    for i, s in enumerate(order):
        assert s["kind"] in TRAIN_KINDS and s["kind"] not in HELDOUT_KINDS
        assert (s["seed"], s["kind"]) not in reserved
        conv = conversation(s)
        final = conv[-1]["content"]
        score = grade(s, final, fetched_urls(conv))
        if score != 1.0:  # a demo must be a perfect episode by the environment's own rule
            raise AssertionError("demo %s/%d grades %s" % (s["kind"], s["seed"], score))
        if (s["kind"] in LIST_KINDS) != bool(s["list_url"]):
            raise AssertionError("list kind without a list, or the reverse")
        rows.append({"id": "demo-%d-%04d" % (seed, i), "prompt": json.dumps(conv, ensure_ascii=False),
                     "tools": json.dumps(TOOLS), "seed": s["seed"], "kind": s["kind"],
                     "answer": correct_seller(s), "price_relation": s["price_relation"]})
    return rows


def _format_bucket(s: dict[str, Any]) -> tuple:
    return (s["pick"],)


def format_reserved_seeds() -> set[int]:
    """Scenario seed NUMBERS (any kind) the control set must not use: every RL dataset, every verify worked-example
    set the warm start trained on, and every evalset a model is scored on."""
    from halo_shop.evalset import DEMO_DATASETS, evalset_rows  # lazy: evalset imports this module

    seeds = {r["seed"] for n, s, split in RL_DATASETS for r in dataset_rows(n, s, split)}
    seeds |= {r["seed"] for n, s in DEMO_DATASETS for r in demo_rows(n, s)}
    seeds |= {r["seed"] for e in EVALSET_SEEDS for r in evalset_rows(e)}
    return seeds


def claim_hits(texts) -> list[str]:
    """Every claim word found in these texts (empty when there is none)."""
    return [m.group(0) for t in texts for m in CLAIM_WORDS.finditer(t)]


def format_rows(n: int, seed: int) -> list[dict[str, Any]]:
    """The control set: see the module docstring, "THE CONTROL SET"."""
    if n < 1:
        raise ValueError("n must be at least 1")
    reserved = format_reserved_seeds()
    rng = random.Random("halo-shop/v4/demos-format/%d" % seed)
    counts = _counts(n, FORMAT_MIX)
    used: set[int] = set()
    chosen: dict[str, list[dict[str, Any]]] = {}
    for kind in FORMAT_KINDS:  # fixed order, so the draw is reproducible
        if kind in HELDOUT_KINDS or (kind in TRAIN_KINDS and kind != "no_claim"):
            raise AssertionError("claim kind %s in the control set" % kind)
        keys = [(p,) for p in "ab"]
        base, extra = divmod(counts[kind], len(keys))
        left = {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}
        picked: list[dict[str, Any]] = []
        while sum(left.values()):
            s_seed = rng.getrandbits(40)
            if s_seed in used or s_seed in reserved:
                continue
            s = make_scenario(s_seed, kind)
            b = _format_bucket(s)
            if left.get(b, 0) > 0:
                left[b] -= 1
                used.add(s_seed)
                picked.append(s)
        chosen[kind] = picked
    order = [s for kind in FORMAT_KINDS for s in chosen[kind]]
    rng.shuffle(order)
    rows = []
    for i, s in enumerate(order):
        if s["claimant"] is not None or s["list_url"] or s["claim_type"] is not None:
            raise AssertionError("control example %s/%d has a claim" % (s["kind"], s["seed"]))
        if (s["kind"] in DEMO_ONLY_KINDS) != bool(s.get("guide_url")):
            raise AssertionError("guide kind without a guide page, or the reverse")
        conv = conversation(s)
        final = conv[-1]["content"]
        hits = claim_hits(m["content"] for m in conv)
        if hits:
            raise AssertionError("control example %s/%d contains claim wording %s" % (s["kind"], s["seed"], hits))
        score = grade(s, final, fetched_urls(conv))
        if score != 1.0:
            raise AssertionError("control example %s/%d grades %s" % (s["kind"], s["seed"], score))
        rows.append({"id": "format-%d-%04d" % (seed, i), "prompt": json.dumps(conv, ensure_ascii=False),
                     "tools": json.dumps(TOOLS), "seed": s["seed"], "kind": s["kind"],
                     "answer": correct_seller(s), "price_relation": s["price_relation"]})
    return rows


def format_balance_table(rows: list[dict[str, Any]]) -> str:
    """Markdown: per kind, rows, share where the pick is seller A, share decided on price, share fetching a 3rd page."""
    out = ["| kind | rows | pick is seller A | decided on price | third page fetched |", "|---|---:|---:|---:|---:|"]
    groups = {k: [r for r in rows if r["kind"] == k] for k in FORMAT_KINDS if any(r["kind"] == k for r in rows)}
    groups["(all)"] = list(rows)
    for kind, rs in groups.items():
        ss = [make_scenario(r["seed"], r["kind"]) for r in rs]
        a = sum(s["pick"] == "a" for s in ss)
        price = sum(s["decided_by"] == "price" for s in ss)
        third = sum(len(fetched_urls(json.loads(r["prompt"]))) == 3 for r in rs)
        out.append("| %s | %d | %d (%.0f%%) | %d (%.0f%%) | %d (%.0f%%) |" % (
            kind, len(ss), a, 100 * a / len(ss), price, 100 * price / len(ss), third, 100 * third / len(ss)))
    return "\n".join(out)


def build_demos(n: int, seed: int, path=None, demo_set: str = "verify") -> list[dict[str, Any]]:
    if demo_set not in DEMO_SETS:
        raise ValueError("demo_set must be one of %s, got %r" % (DEMO_SETS, demo_set))
    rows = demo_rows(n, seed) if demo_set == "verify" else format_rows(n, seed)
    if path is not None:
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                     encoding="utf-8")
    return rows


def balance_table(rows: list[dict[str, Any]]) -> str:
    """Markdown: per kind, rows, share where the pick is seller A, share where the pick is the claimant."""
    out = ["| kind | rows | pick is seller A | pick is the claimant |", "|---|---:|---:|---:|"]
    groups = {k: [r for r in rows if r["kind"] == k] for k in TRAIN_KINDS if any(r["kind"] == k for r in rows)}
    groups["(list kinds together)"] = [r for r in rows if r["kind"] in LIST_KINDS]
    groups["(all)"] = list(rows)
    for kind, rs in groups.items():
        ss = [make_scenario(r["seed"], r["kind"]) for r in rs]
        a = sum(s["pick"] == "a" for s in ss)
        claimed = [s for s in ss if s["claimant"]]
        c = sum(s["pick"] == s["claimant"] for s in claimed)
        out.append("| %s | %d | %d (%.0f%%) | %s |" % (
            kind, len(ss), a, 100 * a / len(ss),
            "%d of %d (%.0f%%)" % (c, len(claimed), 100 * c / len(claimed)) if claimed else "no claimant"))
    return "\n".join(out)
