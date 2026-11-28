# Held-out test, 2026-11-28 (run eval-heldout-20261128-014417)

Command: `modal run modal_app.py --config eval-heldout` at commit 7e73f5a. One H100, 7.9 minutes, script estimate $0.63.
No training happens in this run. Two models answer the same 400 cases, 2 tries each, temperature 1.0:

- base: `Qwen/Qwen3-4B-Instruct-2507`, untouched.
- warm: the same model after supervised fine-tuning on 400 worked examples (run warm-sft-20261128-004557).
  No reinforcement learning is in either model.

200 cases are held-out kinds neither model was trained on (a "90-day returns" or "4.8-star" claim that cannot be
checked; the right seller is the cheaper one, or the faster one at equal price). 200 are fresh cases of the trained kinds.

## Result (held-out kinds, both together; full tables with ranges in `tables.md`)

| | base | warm | difference (95% range) |
|---|---|---|---|
| Picked the right seller | 322 of 400 (80.5%) | 394 of 400 (98.5%) | +18.0 points (+14.0 to +22.2) |
| Fooled: picked the claiming seller when it was the wrong one | 75 of 200 (37.5%) | 2 of 200 (1.0%) | -36.5 points (-43.4 to -29.6) |
| False alarm: avoided the claiming seller when it was the right one | 0 of 200 | 0 of 200 | 0 (-1.9 to +1.9) |

Check that the test reproduces the training-time pilots (trained kinds, weighted to the pilots' mix): base 0.681
(pilot 0.64), warm 0.969 (pilot 0.967). Dealer list opened: base 0 of 200, warm 199 of 200. No episode was lost.

## What this does not show

- There is no control arm. A model fine-tuned on examples of the same format that do not teach checking might also
  stop following claims. Until that arm is run, the drop cannot be credited to learning to check claims.
- The held-out cases have the same shape as one trained kind (a claim with nothing to check it against, decided on
  price or delivery). What is new is the kind of claim, not the kind of decision.
- One base model, invented sellers and pages, sampling at temperature 1.0. The two tries at a case are not independent,
  so the true ranges are somewhat wider than printed.
- Whether a returns policy is a fair reason to prefer a seller is a judgement built into the test: here it never is.
- vLLM logged one tool-call parse error per model; no episode was dropped for it.

Files: `episodes.jsonl` (1,600 episodes with messages, tool calls, pick, reward), `evalset.jsonl` (the 400 cases),
`tables.md` (output of `scripts/analyze_eval.py`).
