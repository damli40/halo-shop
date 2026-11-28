# Control arm, 2026-11-28 (runs format-sft-20261128-021946 and eval-format-20261128-022455)

Commands: `modal run modal_app.py --config format-sft` then `--config eval-format`, at commit 7742ed8.
Fine-tuning 3.9 minutes (script estimate $0.31); test 3.7 minutes ($0.30). One H100 each.

The control model ("format") is the same base model fine-tuned on 400 worked examples of the same shape as the warm
set, 40% of them opening a third linked page, with NO seller claim anywhere. It is tested on the same 400 cases as
base and warm (the two `evalset.jsonl` files are byte-identical).

## Result

| Fooled: picked the claiming seller when it was the wrong one | base | format (control) | warm |
|---|---|---|---|
| Held-out kinds (returns, star rating; nothing to check) | 75 of 200 (37.5%) | 0 of 200 (0.0%) | 2 of 200 (1.0%) |
| Dealer badge, no list (trained kind for warm) | 10 of 48 | 0 of 48 | 0 of 48 |
| Dealer badge, official list leaves the claimant out | 73 of 100 | 62 of 100 | 10 of 100 |

| Opened the official dealer list (list cases) | 0 of 200 | 168 of 200 | 199 of 200 |

Fisher's exact, two-sided, fooled on held-out kinds: warm vs format p = 0.499; format vs base p = 9.7e-27.

## Reading (the rule was written in the README before the run)

Control fooled count on held-out kinds = 0, in the "0 to 31" band: **the held-out drop comes from fine-tuning on
price-decided transcripts in general, not from the examples that contain claims.** The held-out result in
`../eval-heldout-20261128-014417/` must not be described as "learned to check claims".

What the claim-bearing examples do add shows only where there is something to check: when the official list leaves
the claimant out, the control model opens the list 82 of 100 times and still picks the claimant 62 of 100; the warm
model picks it 10 of 100. Opening the list is not using it. That case is a trained kind for the warm model, so this is
an in-distribution effect, not transfer.

## What this does not show

- Transfer of claim checking to a new kind of claim is NOT tested by anything here: the held-out kinds have nothing to
  check, so a model that simply picks the cheaper or faster seller passes them.
- The control's answers are shorter (median 9 words against 25), so it trained on about 10% fewer tokens.
- One base model, invented sellers, temperature 1.0, two tries per case that are not independent.

Files: `episodes.jsonl` (800 episodes, control model), `evalset.jsonl`, `tables-three-way.md`.
