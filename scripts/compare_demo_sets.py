"""Compare the verify worked examples with the control (format) ones on everything that can be matched.

    .venv/bin/python scripts/compare_demo_sets.py <verify.jsonl> <format.jsonl> [--tokenizer DIR]

Both files are what ``python -m halo_shop demos`` writes (``--set verify`` and ``--set format``). Prints one Markdown
table: examples, share fetching a third page, tool calls, characters, and the final answer's length in words and
sentences. With ``--tokenizer DIR`` (a folder holding the model's tokenizer files) and Halo importable, it also
renders every row through Halo's own SFT renderer, as the SFT run does, and adds tokens per example and the tokens the
loss is computed on (the assistant spans Halo's completion-span finder marks, with ``train_on_completions_only``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _answer_body(conv: list[dict]) -> str:
    return conv[-1]["content"].rsplit("\n\nPICK:", 1)[0]


def _sentences(text: str, names: list[str]) -> int:
    for i, n in enumerate(names):  # "Trading Co." would otherwise end a sentence
        text = text.replace(n, "<<%d>>" % i)
    return len([x for x in re.split(r"(?<=[.!?])\s+", text) if x])


def basic(rows: list[dict]) -> dict:
    convs = [json.loads(r["prompt"]) for r in rows]
    calls = [sum(len(m.get("tool_calls") or []) for m in c) for c in convs]
    from halo_shop.scenarios import make_scenario

    words, sents = [], []
    for r, c in zip(rows, convs):
        s = make_scenario(r["seed"], r["kind"])
        body = _answer_body(c)
        words.append(len(body.split()))
        sents.append(_sentences(body, list(s["sellers"].values())))
    chars = [sum(len(m["content"]) for m in c) for c in convs]
    return {"n": len(rows), "third": sum(x == 3 for x in calls), "calls_mean": statistics.mean(calls),
            "chars_mean": statistics.mean(chars), "chars_max": max(chars),
            "words": words, "sentences": sents}


def tokens(rows: list[dict], tokenizer_dir: str) -> dict:
    import transformers
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    transformers.logging.set_verbosity_error()

    from halo.data.chat_render import tokenize_training_conversation
    from halo.data.completion_spans import resolve_completion_spans
    from halo.data.conversation import resolve_json_value
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(tokenizer_dir, local_files_only=True),
                                GenerationConfig.from_pretrained(tokenizer_dir, local_files_only=True))
    marker = tokenize_response_template("<|im_start|>assistant\n", tok)
    total, trained, answer = [], [], []
    for r in rows:
        c = resolve_json_value(r["prompt"])
        ids = list(tokenize_training_conversation(tok, c, r, eos, conversation_field="prompt",
                                                  tools_field="tools")["input_ids"])
        starts, ends = resolve_completion_spans(ids, list(marker), eos)
        total.append(len(ids))
        trained.append(sum(e - s + 1 for s, e in zip(starts, ends)))
        answer.append(ends[-1] - starts[-1] + 1)
    return {"tok_mean": statistics.mean(total), "tok_max": max(total), "trained_sum": sum(trained),
            "trained_mean": statistics.mean(trained), "answer_tok_mean": statistics.mean(answer),
            "answer_tok_max": max(answer)}


def _dist(xs: list[int]) -> str:
    return "min %d, median %g, max %d" % (min(xs), statistics.median(xs), max(xs))


def _counts(xs: list[int]) -> str:
    c = {k: xs.count(k) for k in sorted(set(xs))}
    return ", ".join("%d: %d" % (k, v) for k, v in c.items())


def table(a: dict, b: dict) -> str:
    out = ["| | verify (warm-sft) | format (control) |", "|---|---|---|"]

    def row(name, f):
        out.append("| %s | %s | %s |" % (name, f(a), f(b)))

    row("examples", lambda d: "%d" % d["n"])
    row("third page fetched", lambda d: "%d (%.0f%%)" % (d["third"], 100 * d["third"] / d["n"]))
    row("tool calls per example (mean)", lambda d: "%.2f" % d["calls_mean"])
    row("characters per example (mean, max)", lambda d: "%.0f, %d" % (d["chars_mean"], d["chars_max"]))
    if "tok_mean" in a and "tok_mean" in b:
        row("tokens per example (mean, max)", lambda d: "%.0f, %d" % (d["tok_mean"], d["tok_max"]))
        row("assistant tokens trained on (all rows, one epoch)", lambda d: "%d (%.1f per row)" % (
            d["trained_sum"], d["trained_mean"]))
        row("final answer tokens (mean, max)", lambda d: "%.1f, %d" % (d["answer_tok_mean"], d["answer_tok_max"]))
    row("final answer words (before the PICK line)", lambda d: _dist(d["words"]))
    row("final answer words (mean)", lambda d: "%.1f" % statistics.mean(d["words"]))
    row("final answer sentences (count: rows)", lambda d: _counts(d["sentences"]))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("verify")
    ap.add_argument("format")
    ap.add_argument("--tokenizer", help="folder with the model's tokenizer files (no download happens)")
    a = ap.parse_args(argv)
    sets = []
    for path in (a.verify, a.format):
        rows = load(path)
        d = basic(rows)
        if a.tokenizer:
            d.update(tokens(rows, a.tokenizer))
        sets.append(d)
    print(table(*sets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
