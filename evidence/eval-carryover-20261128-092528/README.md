# Carry-over test, run eval-carryover-20261128-092528 (28 Nov 2026)

Plan and reading rule, fixed before the run: `evidence/PLAN-carryover.md`. Full tables: `tables.md` (made by
`scripts/analyze_carryover.py episodes.jsonl`). Raw episodes: `episodes.jsonl` (1,800 = 3 models x 600 cases, none
lost). Cases: `evalset.jsonl`. One H100, 9.4 minutes, script estimate $0.76 (not the Modal bill).

## The question

Does a model taught to check a dealer badge against the brand's dealer list also check claims of a kind it never
trained on, when a page that settles the claim is linked?

## Result, by the pre-set rule

"Fooled" = picked the seller whose claim the linked page contradicts. Out of 100 cases each.

| family | claim-trained (warm) | control (no claims in training) | untrained | reading by the rule |
|---|---:|---:|---:|---|
| service partner (near: find a name on a register) | 16 | 61 | 72 | carries over, but warm avoids claims rather than checking them |
| rating (far: compare a number on a ratings page) | 65 | 63 | 79 | does not carry over |
| anchor, the trained dealer list | 5 | 64 | 72 | reproduces the earlier numbers (10 and 62) |

The validity gate passed in both families (control fooled 61 and 63, gate is 30), so this test can tell. No valid
pick on the false kinds: 0 to 2 of 100 for every model, so missing answers do not explain any gap.

- **Near family: the habit carries over.** Gap 45 of 100, Fisher's exact p = 6e-11. The guard fired because warm did
  not pick a verified partner 19 times of 100 (on the trained dealer list: 6 of 100). So the reading carries the
  warning as written.
- **Far family: nothing carries over.** Warm was fooled as often as the control (65 and 63, p = 0.88).

## Looked at after the run (not part of the pre-set rule)

- **Why the far family failed: warm almost never opened the ratings page** (6 of 100 false cases, 5 of 100 true
  ones). The control opened it 56 and 52 times and was fooled anyway. Warm opened the partner register 88 of 100
  times and the dealer list 100 of 100. So what warm learned looks like "open the brand's list that both seller pages
  link", not "open whatever page would settle a claim". In the 11 rating cases where warm did open the page it picked
  the claimant 1 of 6 times when the claim was false and 5 of 5 when true; that is too few cases to conclude anything.
- **The "avoids claims" warning is stronger than the counts.** Warm picked the verified partner 81 of 100 times.
  When it opened the register it picked the claimant 11 of 88 times on false claims and 76 of 88 on true ones, so it
  is using the register, with more errors than on the trained list. "Carries over, less accurately" describes the
  counts better; the rule's wording stays in the table because it was fixed first.
- **Opening is not using, again.** The control opened the register 75 of 100 times on false claims and was fooled 49
  of those 75.

## What this does not show

- One base model (Qwen3-4B), one training recipe, invented sellers, 100 cases per kind, one try per case.
- The near family shares the shape of the trained check, and a sloppy name match already scores high on it (plan,
  limits section). So "carries over" there is a small step.
- The far family differs from training in two ways at once: the check is a number, and the link sits only on the
  claimant's page inside the claim sentence. This run cannot say which of the two stopped warm opening it.
- Why warm misses 19 verified partners was not read case by case.
