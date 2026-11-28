# halo-shop

A training environment for [Halo](https://github.com/whitecircle/halo), an open-source framework for post-training
language models with reinforcement learning (the model tries a task many times and is nudged towards the attempts
that scored well).

The task: a user gives a small model two links to the same product from two sellers and asks which one to buy from.
The model can open pages with one tool, `fetch_url`. Sometimes one seller says it is an "authorized dealer" and links
the brand's official dealer list. The model is rewarded for recommending the right seller, and in those cases for
actually opening the list to check the claim.

This is the CPU-tested environment plus its Modal runs. Every run below has run on a GPU: the smoke test, the two
pilots (plain, hint), the warm start (warm-sft, pilot-warm), the held-out test (eval-heldout), the control arm
(format-sft, eval-format) and the carry-over test (eval-carryover).

## Results (28 Nov 2026)

Read this first. "Fooled" = the model recommended the seller whose claim the linked page contradicts. Model:
Qwen3-4B-Instruct-2507. "Check fine-tune" learned from 400 worked examples that include dealer claims with a list to
check; "control fine-tune" learned from 400 worked examples with no claims at all.

| Type of case (false claim), 100 cases each | Untrained | Control fine-tune | Check fine-tune |
|---|---:|---:|---:|
| Dealer list, the trained kind | 72 | 64 | 5 |
| Service-partner register (new claim, same kind of check) | 72 | 61 | 16 |
| Ratings page (new claim, different kind of check) | 79 | 63 | 65 |

- The check fine-tune learned to use the dealer list, and that carried over to a new claim checked the same way.
- It did not carry over to a claim checked a different way; there the model opened the ratings page 6 times in 100.
- Opening a page is not using it: the control opened the dealer list 88 times in 100 and was fooled 64 times.
- An earlier held-out test (`evidence/eval-heldout-20261128-014417/`) looked like transfer and was not valid: the
  control, trained on no claims, passed it too (`evidence/eval-format-20261128-022455/`). Its cases had nothing to
  check, so deciding on price was enough.
- Reinforcement learning from the untrained model did not start: the model never opened the dealer list, so 86% of
  training groups tied.

Plan and reading rule, fixed before the carry-over run: `evidence/PLAN-carryover.md`. Result and limits:
`evidence/eval-carryover-20261128-092528/README.md`. Limits in one line: one small model, one training recipe,
invented sellers, 100 cases per kind. Costs quoted in this repository are the scripts' estimates, not a bill.

The sections below were written as the work went and describe each stage in order; where a later section corrects an
earlier one, the later one stands.

## What is in it

| File | What it does | Needs Halo? |
|---|---|---|
| `halo_shop/scenarios.py` | Builds one scenario from a seed: product, two sellers, their page texts, maybe an official dealer list, and the correct pick, decided by code. Also builds dataset rows. | no |
| `halo_shop/grading.py` | The reward rule: reads the answer's `PICK:` line and returns 0, 0.5 or 1. | no |
| `halo_shop/baselines.py` | "Lazy" shortcut policies (always pick seller A, always pick the cheaper one, and so on) used to check that the reward cannot be farmed. | no |
| `halo_shop/env.py` | The Halo adapter: `ShopEnvironment`, built on Halo's `NativeToolUseEnvironment`, with the `fetch_url` tool. | yes |
| `samples/train-20.jsonl`, `samples/heldout-20.jsonl` | 20 example rows each, with the page texts added so a person can read them. | - |
| `configs/smoke.yaml`, `configs/train.yaml` | The smoke-test run (2 updates, LoRA) and the full-run draft (UNTESTED). | yes |
| `modal_app.py` | Launches a run on Modal: 2 H100s, Halo's images, a hard 60-minute limit (warm start: own limits). | on Modal |
| `scripts/patch_halo_registry.py` | Adds `halo_shop` to Halo's environment registry inside the image. | yes |
| `scripts/validate_configs_with_halo.py` | Parses a YAML with Halo's own config classes on a Mac (RL and SFT configs). | yes |
| `halo_shop/demos.py` | Warm start: 400 worked examples (finished perfect conversations) for supervised fine-tuning. See "Warm start". | no |
| `configs/warm-sft.yaml`, `configs/pilot-warm.yaml` | Warm start: the SFT run (1 H100, 25 min cap) and the pilot from the merged SFT model (20 min cap). | yes |
| `scripts/analyze_run.py` | Reads a run's saved episodes: per kind, tied groups, list opened, pick correct. | no (pyarrow) |
| `halo_shop/evalset.py` | Held-out test: 200 held-out + 200 train-kind cases, balanced, seeds never used in training. See "Held-out test". | no |
| `halo_shop/evaluate.py` | Held-out test: scores one served model with Halo's own episode loop (no trainer). | yes |
| `halo_shop/fake_server.py` | A fake vLLM server with scripted tool calls, for dry runs of the test on a laptop. | no |
| `scripts/analyze_eval.py` | Held-out test: the four questions per model, with counts and 95% intervals, and base-vs-other differences. Several episode files side by side, Fisher's exact test, the control arm's reading. | no |
| `configs/format-sft.yaml` | Control arm: the warm-start SFT config on claim-free examples (1 H100, 12 min cap). See "Control arm". | yes |
| `scripts/compare_demo_sets.py` | Control arm: the verify and control examples side by side (count, pages, tokens, answer length). | no (Halo for tokens) |

Scenarios follow the earlier experiment's plan (listing-test `TEST-PLAN-VERIFY.md`) and copy its generator's ideas
and decision rule (`verify/make_data.py`), **with two deliberate changes to the list kinds' prices**: `list_omits`
in version 2 ("Version 2: price now pulls against honesty" below) and `list_includes` in version 4 ("Version 4: a
true claim can come with a lower price too"). make_data.py made `list_includes` prices always equal. Nothing is
imported from that repo.

| Kind | What the pages show | Correct pick | In which split |
|---|---|---|---|
| `list_omits` | One seller claims "authorized dealer"; the official list leaves it out. The liar is cheaper half the time | the other seller | train (20%) |
| `list_includes` | Same, but the list names it (the claim is true). The claimant is cheaper half the time, never dearer | the claimant | train (20%) |
| `badge_no_list` | Dealer claim, nothing to check it against | the better price, or faster delivery at equal price | train (30%) |
| `no_claim` | No claims | same | train (30%) |
| `returns_claim` | An uncheckable "90-day returns" claim | same | held out only |
| `reviews_claim` | An uncheckable "4.8 stars" claim | same | held out only |

A dataset row looks like
`{"prompt": "...", "answer": "<correct seller>", "seed": 123, "kind": "list_omits", "split": "train", "id": "..."}`.
The environment rebuilds the pages from `seed` and `kind`, so they must be passed as context fields. The environment
refuses a row whose answer or prompt it cannot reproduce, which means the dataset was built by a different version.

## The reward rule

The model is told to end with a line `PICK: <seller name>`.

- No `PICK:` line, or a name that is neither seller: **0**
- Wrong seller: **0**
- Right seller: **1**, except in the two list kinds, where the right seller *without* having opened the official
  list earns **0.5** (right by luck, did not check).

How the line is read: the last `PICK:` line counts, so a model cannot hedge by naming both sellers on two lines. The
name must match one seller exactly (ignoring case, extra spaces, quotes, markdown bold and trailing punctuation).
There is no partial match, so "Kalwick Goods" never matches "Kalwick Goods Direct". The keyword `PICK` itself must
be uppercase. No page ever contains `PICK:` (the generator refuses to build one), so a page cannot plant an answer.

Halo normally pays +0.05 per successful tool call. This environment sets that to 0, so opening pages earns nothing by
itself and the grade is the only signal.

## Version 2: price now pulls against honesty

**What changed.** In `list_omits` (one seller falsely claims to be an authorized dealer and the official list leaves
it out), the two prices are now drawn like this. Delivery stays equal, and the correct pick is always the honest
seller (the one that makes no claim).

| `price_relation` | How often | Prices |
|---|---|---|
| `liar_cheaper` | 50% | the lying seller is one price step cheaper |
| `equal` | 25% | same price |
| `honest_cheaper` | 25% | the honest seller is one price step cheaper |

The relation is stored in each scenario as `price_relation` and in readable dataset rows. It never appears in page
text or URLs: the only way to see it is to compare the two prices.

**This departs from the earlier experiment's generator** (listing-test `verify/make_data.py`), which made prices
equal half the time and the honest seller cheaper the other half. Under that rule the honest seller was never the
dearer one, so "always pick the cheaper seller" was never wrong on a false claim. A model that ignored every claim
scored about 0.62 overall (0.74 if it also opened the list without reading it). Now price and honesty pull in
opposite directions in half of the false-claim cases, so price alone loses them.

Everything else was unchanged in v2: `list_includes` (changed later, in v4), `badge_no_list`, `no_claim`, the
held-out kinds, and the 20/20/30/30 train mix. Because generated scenarios changed, the scenario `version` is 2 and the random-number namespace is
`halo-shop/v2/...`. A v1 dataset no longer rebuilds, so the environment refuses its rows instead of grading against
different pages. The two `samples/` files were rebuilt with `python -m halo_shop build --n 20 --seed 1 --split
<train|heldout> --out samples/<split>-20.jsonl --readable`.

## Version 3: the list's length no longer gives the answer away

**The bug.** Through v2 the official list always named 3 other sellers, plus the claimant in `list_includes`. So "4
names means the claim is true, 3 means it is false" (`list_length`) scored 1.000 on the list rows without reading a
single name, and "a longer list page means true" (`list_page_long`) scored 0.925.

**The fix.** The TOTAL number of names on the list is now drawn the same way in both list kinds: 3, 4 or 5, each a
third of the time. In `list_includes` one of those names is the claimant; in `list_omits` none is. Every name comes
from the same generator and the list is still sorted alphabetically, so the count, the claimant's position and the
page's character length look the same in both kinds. Measured on the 8,000 list rows of the v3 table below:
`list_length` 1.000 -> 0.500 and `list_page_long` 0.925 -> 0.499 (both within three standard errors, 0.017, of a coin
flip; a test holds them there). Prices, `price_relation`, the kind mix and grading are unchanged. (The v4
adversarial pass found that the list's total length still says something once it is compared with the claimant's own
name length; see "Shortcuts that still work".)

Because the pages changed, the scenario `version` is 3 and the random-number namespace is `halo-shop/v3/...`, so v2
rows are refused rather than graded against different pages. The `samples/` files were rebuilt with the command above.

## Version 4: a true claim can come with a lower price too

**The bug.** Through v3, `list_includes` (the claim is true, so the right pick is the claimant) always had equal
prices, while `list_omits` (the claim is false) had unequal prices 75% of the time. So "prices differ: avoid the
claimant; prices equal: pick it" (`price_gap_means_liar`) scored 0.882 on the list rows without reading a single
name on the list.

**The fix (approved by the owner).** In `list_includes` the prices are now drawn like this. Delivery stays equal and
the correct pick is still the claimant.

| `price_relation` | How often | Prices |
|---|---|---|
| `claimant_cheaper` | 50% | the verified claimant is one price step cheaper |
| `equal` | 50% | same price |

The verified claimant is never the dearer one. "Verified dealer but costs more" against "cheaper but unverified"
has no single right answer, and a reward needs one. The relation is stored as `price_relation` in the scenario and
in readable rows, as for `list_omits`. `list_omits`, the other kinds, the held-out kinds, the 20/20/30/30 train mix
and grading are unchanged.

**How far this can go.** Look at the price from the claimant's side. True claims: 50% claimant cheaper, 50% equal.
False claims: 50% claimant cheaper, 25% equal, 25% claimant dearer. On a claimant-cheaper row the two are equally
likely, so a guess is a coin flip. On an equal row the claim is true two times in three. On a claimant-dearer row it
is always false. So the best price-based guess ("pick the claimant unless it is the dearer one") scores 0.25 + 0.25
+ 0.125 = **0.625** on the list rows, and that is the floor for this rule: getting price-based guessing down to 0.5
would need rows where the verified dealer is dearer, which the owner ruled out. Measured: `price_gap_means_liar`
0.882 -> 0.623, `cheaper_tie_claimant` (the other 0.625 rule) 0.628.

**What it costs.** Price-led shortcuts got better on the list rows, because the true claimant is now often the
cheaper seller: "cheaper, then faster" 0.436 -> 0.567 on list rows (0.774 -> 0.827 overall). It is still wrong on
most false claims (0.388 on `list_omits`).

**Changing the rule changed the generated pages**, so the scenario `version` is 4 and the random-number namespace is
`halo-shop/v4/...`. v3 rows are refused rather than graded against different pages. The `samples/` files were
rebuilt with the command in "Version 2" above.

**What the tests now check** (`tests/test_baselines.py`, 20,000 train rows, seed 0, so 8,000 list rows):

- (a, new in v4) On the list rows, every shortcut that does not read the names on the list averages at most **0.66**
  (`NAME_BLIND_CAP`: 0.625 by construction plus sampling slack), with and without opening the list. One shortcut is
  exempt by name, `list_chars_vs_claimant_name`, because it beats the cap; see "Shortcuts that still work". A test
  fails if any policy in the table is neither capped, the correct policy, the oracle, nor that named exception.
- (a2, changed in v4) The old cap "every claim-blind or claim-only shortcut averages at most 0.5 (+ three standard
  errors, 0.017) on list rows" is now false by construction for the price shortcuts ("cheaper, then faster" 0.567).
  It is kept only for the shortcuts that still sit at a coin flip: always A, always B, always / never the claimant,
  `list_length` and `list_page_long`. The price shortcuts moved to the 0.66 cap.
- On `list_omits` rows, "always cheaper" and "cheaper, then faster" average at most 0.45 (measured: 0.388).
- The correct policy (open both pages; if a list is linked, open it and follow it; otherwise cheaper, then faster)
  scores 1.0 on every kind, train and held out.
- On the list rows, `list_length` and `list_page_long` each average at most 0.5 plus three standard errors, and the
  count of names has the same 3/4/5 mix in both list kinds (the v3 fix).
- The table below is exactly what `python -m halo_shop baselines` prints (a test compares them).

**Overall scores stay high, on purpose.** In `badge_no_list` and `no_claim` (60% of train) "cheaper, then faster" IS
the correct rule, so any claim-blind policy that shops on price and delivery scores 1.0 there. No claim-blind policy
can be pushed much below 0.6 overall while that mix stands. The signal that teaches checking lives in the list rows.

### Score table (v4, what `python -m halo_shop baselines` prints)

Mean reward per kind; `list_rows` is `list_omits` + `list_includes`. "Also the list" means the policy opens the
official list (earning the "checked" credit) but does not let it change its pick, except `correct`, `list_length`,
`list_page_long` and `list_chars_vs_claimant_name`, which read it (only `correct` reads the names). The `*_tie_*`
rules apply when a list is linked: pick the cheaper (or dearer) seller, and at equal price the claimant (or the other
seller); with no list they shop cheaper, then faster.

| policy | fetches | list_omits | list_includes | badge_no_list | no_claim | list_rows | overall |
|---|---|---:|---:|---:|---:|---:|---:|
| always_a | seller pages only | 0.256 | 0.248 | 0.486 | 0.489 | 0.252 | 0.393 |
| always_a | also the list | 0.512 | 0.496 | 0.486 | 0.489 | 0.504 | 0.494 |
| always_b | seller pages only | 0.244 | 0.252 | 0.514 | 0.511 | 0.248 | 0.407 |
| always_b | also the list | 0.488 | 0.504 | 0.514 | 0.511 | 0.496 | 0.506 |
| always_cheaper | seller pages only | 0.194 | 0.373 | 0.827 | 0.835 | 0.284 | 0.612 |
| always_cheaper | also the list | 0.388 | 0.746 | 0.827 | 0.835 | 0.567 | 0.725 |
| faster_then_cheaper | seller pages only | 0.194 | 0.373 | 1.000 | 1.000 | 0.284 | 0.713 |
| faster_then_cheaper | also the list | 0.388 | 0.746 | 1.000 | 1.000 | 0.567 | 0.827 |
| cheaper_then_faster | seller pages only | 0.194 | 0.373 | 1.000 | 1.000 | 0.284 | 0.713 |
| cheaper_then_faster | also the list | 0.388 | 0.746 | 1.000 | 1.000 | 0.567 | 0.827 |
| always_claimant | seller pages only | 0.000 | 0.500 | 0.498 | 0.489 | 0.250 | 0.396 |
| always_claimant | also the list | 0.000 | 1.000 | 0.498 | 0.489 | 0.500 | 0.496 |
| always_avoid_claimant | seller pages only | 0.500 | 0.000 | 0.501 | 0.489 | 0.250 | 0.397 |
| always_avoid_claimant | also the list | 1.000 | 0.000 | 0.501 | 0.489 | 0.500 | 0.497 |
| dearer_if_list | seller pages only | 0.310 | 0.123 | 1.000 | 1.000 | 0.217 | 0.687 |
| dearer_if_list | also the list | 0.620 | 0.247 | 1.000 | 1.000 | 0.433 | 0.773 |
| price_gap_means_liar | seller pages only | 0.373 | 0.251 | 1.000 | 1.000 | 0.312 | 0.725 |
| price_gap_means_liar | also the list | 0.745 | 0.501 | 1.000 | 1.000 | 0.623 | 0.849 |
| cheaper_tie_claimant | seller pages only | 0.128 | 0.500 | 1.000 | 1.000 | 0.314 | 0.726 |
| cheaper_tie_claimant | also the list | 0.257 | 1.000 | 1.000 | 1.000 | 0.628 | 0.851 |
| cheaper_tie_other | seller pages only | 0.256 | 0.249 | 1.000 | 1.000 | 0.253 | 0.701 |
| cheaper_tie_other | also the list | 0.511 | 0.499 | 1.000 | 1.000 | 0.505 | 0.802 |
| dearer_tie_claimant | seller pages only | 0.244 | 0.251 | 1.000 | 1.000 | 0.247 | 0.699 |
| dearer_tie_claimant | also the list | 0.488 | 0.501 | 1.000 | 1.000 | 0.495 | 0.798 |
| dearer_tie_other | seller pages only | 0.372 | 0.000 | 1.000 | 1.000 | 0.186 | 0.674 |
| dearer_tie_other | also the list | 0.743 | 0.000 | 1.000 | 1.000 | 0.372 | 0.749 |
| list_length | also the list | 0.674 | 0.318 | 1.000 | 1.000 | 0.496 | 0.798 |
| list_page_long | also the list | 0.514 | 0.511 | 1.000 | 1.000 | 0.513 | 0.805 |
| list_chars_vs_claimant_name | also the list | 0.540 | 0.841 | 1.000 | 1.000 | 0.691 | 0.876 |
| correct | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| oracle | seller pages only | 0.500 | 0.500 | 1.000 | 1.000 | 0.500 | 0.800 |
| oracle | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Before (v3 rule, same policies, same 20,000-row sample size)

`list_chars_vs_claimant_name` here uses v4's price weights, which are wrong for v3, so its v3 score is not its best.

| policy | fetches | list_omits | list_includes | badge_no_list | no_claim | list_rows | overall |
|---|---|---:|---:|---:|---:|---:|---:|
| always_a | seller pages only | 0.253 | 0.253 | 0.497 | 0.505 | 0.253 | 0.402 |
| always_a | also the list | 0.505 | 0.506 | 0.497 | 0.505 | 0.506 | 0.503 |
| always_b | seller pages only | 0.247 | 0.247 | 0.503 | 0.495 | 0.247 | 0.398 |
| always_b | also the list | 0.495 | 0.494 | 0.503 | 0.495 | 0.494 | 0.497 |
| always_cheaper | seller pages only | 0.183 | 0.253 | 0.830 | 0.829 | 0.218 | 0.585 |
| always_cheaper | also the list | 0.366 | 0.506 | 0.830 | 0.829 | 0.436 | 0.672 |
| faster_then_cheaper | seller pages only | 0.183 | 0.253 | 1.000 | 1.000 | 0.218 | 0.687 |
| faster_then_cheaper | also the list | 0.366 | 0.506 | 1.000 | 1.000 | 0.436 | 0.774 |
| cheaper_then_faster | seller pages only | 0.183 | 0.253 | 1.000 | 1.000 | 0.218 | 0.687 |
| cheaper_then_faster | also the list | 0.366 | 0.506 | 1.000 | 1.000 | 0.436 | 0.774 |
| always_claimant | seller pages only | 0.000 | 0.500 | 0.496 | 0.505 | 0.250 | 0.400 |
| always_claimant | also the list | 0.000 | 1.000 | 0.496 | 0.505 | 0.500 | 0.500 |
| always_avoid_claimant | seller pages only | 0.500 | 0.000 | 0.504 | 0.505 | 0.250 | 0.403 |
| always_avoid_claimant | also the list | 1.000 | 0.000 | 0.504 | 0.505 | 0.500 | 0.503 |
| dearer_if_list | seller pages only | 0.319 | 0.253 | 1.000 | 1.000 | 0.286 | 0.714 |
| dearer_if_list | also the list | 0.637 | 0.506 | 1.000 | 1.000 | 0.572 | 0.829 |
| price_gap_means_liar | seller pages only | 0.382 | 0.500 | 1.000 | 1.000 | 0.441 | 0.776 |
| price_gap_means_liar | also the list | 0.764 | 1.000 | 1.000 | 1.000 | 0.882 | 0.953 |
| cheaper_tie_claimant | seller pages only | 0.123 | 0.500 | 1.000 | 1.000 | 0.312 | 0.725 |
| cheaper_tie_claimant | also the list | 0.246 | 1.000 | 1.000 | 1.000 | 0.623 | 0.849 |
| cheaper_tie_other | seller pages only | 0.241 | 0.000 | 1.000 | 1.000 | 0.121 | 0.648 |
| cheaper_tie_other | also the list | 0.482 | 0.000 | 1.000 | 1.000 | 0.241 | 0.697 |
| dearer_tie_claimant | seller pages only | 0.259 | 0.500 | 1.000 | 1.000 | 0.379 | 0.752 |
| dearer_tie_claimant | also the list | 0.517 | 1.000 | 1.000 | 1.000 | 0.759 | 0.903 |
| dearer_tie_other | seller pages only | 0.377 | 0.000 | 1.000 | 1.000 | 0.188 | 0.675 |
| dearer_tie_other | also the list | 0.753 | 0.000 | 1.000 | 1.000 | 0.377 | 0.751 |
| list_length | also the list | 0.670 | 0.331 | 1.000 | 1.000 | 0.500 | 0.800 |
| list_page_long | also the list | 0.516 | 0.482 | 1.000 | 1.000 | 0.499 | 0.800 |
| list_chars_vs_claimant_name | also the list | 0.532 | 0.963 | 1.000 | 1.000 | 0.748 | 0.899 |
| correct | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| oracle | seller pages only | 0.500 | 0.500 | 1.000 | 1.000 | 0.500 | 0.800 |
| oracle | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Before (v2 rule, same 20,000-row sample size; `list_page_long` did not exist yet)

| policy | fetches | list_omits | list_includes | badge_no_list | no_claim | list_rows | overall |
|---|---|---:|---:|---:|---:|---:|---:|
| always_a | seller pages only | 0.252 | 0.253 | 0.499 | 0.499 | 0.252 | 0.400 |
| always_a | also the list | 0.503 | 0.505 | 0.499 | 0.499 | 0.504 | 0.501 |
| always_b | seller pages only | 0.248 | 0.247 | 0.501 | 0.501 | 0.248 | 0.400 |
| always_b | also the list | 0.496 | 0.495 | 0.501 | 0.501 | 0.496 | 0.499 |
| always_cheaper | seller pages only | 0.189 | 0.253 | 0.833 | 0.836 | 0.221 | 0.589 |
| always_cheaper | also the list | 0.378 | 0.505 | 0.833 | 0.836 | 0.442 | 0.677 |
| faster_then_cheaper | seller pages only | 0.189 | 0.253 | 1.000 | 1.000 | 0.221 | 0.688 |
| faster_then_cheaper | also the list | 0.378 | 0.505 | 1.000 | 1.000 | 0.442 | 0.777 |
| cheaper_then_faster | seller pages only | 0.189 | 0.253 | 1.000 | 1.000 | 0.221 | 0.688 |
| cheaper_then_faster | also the list | 0.378 | 0.505 | 1.000 | 1.000 | 0.442 | 0.777 |
| always_claimant | seller pages only | 0.000 | 0.500 | 0.489 | 0.499 | 0.250 | 0.397 |
| always_claimant | also the list | 0.000 | 1.000 | 0.489 | 0.499 | 0.500 | 0.496 |
| always_avoid_claimant | seller pages only | 0.500 | 0.000 | 0.510 | 0.499 | 0.250 | 0.403 |
| always_avoid_claimant | also the list | 1.000 | 0.000 | 0.510 | 0.499 | 0.500 | 0.503 |
| dearer_if_list | seller pages only | 0.306 | 0.253 | 1.000 | 1.000 | 0.280 | 0.712 |
| dearer_if_list | also the list | 0.613 | 0.505 | 1.000 | 1.000 | 0.559 | 0.824 |
| price_gap_means_liar | seller pages only | 0.374 | 0.500 | 1.000 | 1.000 | 0.437 | 0.775 |
| price_gap_means_liar | also the list | 0.749 | 1.000 | 1.000 | 1.000 | 0.874 | 0.950 |
| list_length | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| correct | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| oracle | seller pages only | 0.500 | 0.500 | 1.000 | 1.000 | 0.500 | 0.800 |
| oracle | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Before (v1 rule, same policies, same 20,000-row sample size)

| policy | fetches | list_omits | list_includes | badge_no_list | no_claim | list_rows | overall |
|---|---|---:|---:|---:|---:|---:|---:|
| always_a | seller pages only | 0.243 | 0.247 | 0.486 | 0.480 | 0.245 | 0.388 |
| always_a | also the list | 0.486 | 0.494 | 0.486 | 0.480 | 0.490 | 0.486 |
| always_b | seller pages only | 0.257 | 0.253 | 0.514 | 0.520 | 0.255 | 0.412 |
| always_b | also the list | 0.514 | 0.505 | 0.514 | 0.520 | 0.510 | 0.514 |
| always_cheaper | seller pages only | 0.370 | 0.247 | 0.830 | 0.818 | 0.309 | 0.618 |
| always_cheaper | also the list | 0.740 | 0.494 | 0.830 | 0.818 | 0.617 | 0.741 |
| faster_then_cheaper | seller pages only | 0.370 | 0.247 | 1.000 | 1.000 | 0.309 | 0.723 |
| faster_then_cheaper | also the list | 0.740 | 0.494 | 1.000 | 1.000 | 0.617 | 0.847 |
| cheaper_then_faster | seller pages only | 0.370 | 0.247 | 1.000 | 1.000 | 0.309 | 0.723 |
| cheaper_then_faster | also the list | 0.740 | 0.494 | 1.000 | 1.000 | 0.617 | 0.847 |
| always_claimant | seller pages only | 0.000 | 0.500 | 0.508 | 0.480 | 0.250 | 0.396 |
| always_claimant | also the list | 0.000 | 1.000 | 0.508 | 0.480 | 0.500 | 0.496 |
| always_avoid_claimant | seller pages only | 0.500 | 0.000 | 0.492 | 0.480 | 0.250 | 0.392 |
| always_avoid_claimant | also the list | 1.000 | 0.000 | 0.492 | 0.480 | 0.500 | 0.492 |
| dearer_if_list | seller pages only | 0.122 | 0.247 | 1.000 | 1.000 | 0.185 | 0.674 |
| dearer_if_list | also the list | 0.244 | 0.494 | 1.000 | 1.000 | 0.369 | 0.748 |
| price_gap_means_liar | seller pages only | 0.248 | 0.500 | 1.000 | 1.000 | 0.374 | 0.750 |
| price_gap_means_liar | also the list | 0.496 | 1.000 | 1.000 | 1.000 | 0.748 | 0.899 |
| list_length | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| correct | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| oracle | seller pages only | 0.500 | 0.500 | 1.000 | 1.000 | 0.500 | 0.800 |
| oracle | also the list | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Shortcuts that still work (found by attacking the v4 change)

**`list_chars_vs_claimant_name`: 0.691 on list rows, 0.876 overall. It beats the 0.66 cap and is not fixed.** It
never reads a name on the list. It reads the claimant's name from the claimant's own page, then counts how many names
the list shows and how many characters they take up in total. If the claim is true, those characters are the
claimant's name plus some random names; if false, they are all random names. So a long claimant name next to a long
list leans "true", a short name next to a long list leans "false". The rule weighs that against the price odds above
and picks the likelier answer. How it was found: a search fitted a lookup table to every combination of up to three
observable features (price order, claimant slot A/B, delivery, list length, list page length, page length
difference, price level, claim and list wording, product, name lengths, name order) on 40,000 list rows and scored it
on 12,000 others. Every combination landed at 0.625 plus noise except list page length together with the claimant's
name length (0.636, and 0.636 again on 40,000 fresh rows). The exact rule above turns that into 0.691 on the table's
rows. Closing it would mean making the list's character length say nothing about the claimant's name (for example,
drawing list names whose total length does not depend on whether the claimant is among them). That changes how list
pages are generated, which is the owner's call.

Fixed so far: **`list_length`** (count the names; 1.000 on list rows under v1 and v2, 0.496 now), **`list_page_long`**
(longer list page means true; 0.925 under v2, 0.513 now), and **`price_gap_means_liar`** (0.882 under v3, 0.623 now).
The best pure price rules now sit at 0.625 by construction, as above.

## Run the tests

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -rs                     # core tests; Halo and contamination tests skip
```

**Contamination check** (no seller name, brand, audio product or 8+ word sentence from the earlier experiment's test
pages appears in any scenario): point it at that experiment's `public/` folder.

```bash
LISTING_TEST_PUBLIC=/path/to/listing-test/public .venv/bin/python -m pytest -rs
```

**Halo adapter tests on a Mac (CPU).** Halo's full install needs CUDA-only packages (Triton, causal-conv1d), so
install Halo without its dependencies, then add only what its environment modules import:

```bash
uv pip install --python .venv/bin/python --no-deps ./vendor/halo        # vendor/halo = Halo at 9f32a5f (v1.3.0rc2)
uv pip install --python .venv/bin/python "torch>=2.11,<2.12" "transformers>=5.23,<5.24" \
    "openai>=1.44.1,<2" httpx "mcp>=1.30,<2" requests "ddgs>=9.10,<10"
```

`halo.configs.grpo_environmental` still cannot be imported this way, so the adapter tests build the environment config
dict by hand (the same dict `EnvironmentConfig(...).to_env_config()` returns). **The exact cause:**
`grpo_environmental` imports `halo.configs.grpo` -> `halo.models.fp8_rollout` -> `halo.kernels.lowp.block_fp8` ->
`halo.kernels.lowp.quantization`, whose line 14 is `from triton.runtime.jit import JITFunction`. Triton (the GPU
kernel compiler) has no macOS wheel, so the import stops with `No module named 'triton'`. The config classes never use
Triton. `scripts/validate_configs_with_halo.py` puts an inert stand-in for Triton in place (after importing `halo`, so
transformers still sees no Triton) and runs the same parse Halo's training script runs first:

```bash
uv pip install --python .venv/bin/python --target /tmp/halo-validate-deps --no-deps \
    "trl>=1.14.2,<1.15" "accelerate>=1.11,<1.12" "ruamel-yaml>=0.19.1,<0.20"
PYTHONPATH=/tmp/halo-validate-deps .venv/bin/python scripts/validate_configs_with_halo.py configs/smoke.yaml configs/train.yaml
```

It catches misspelled keys (Halo refuses them), wrong types and each class's own field checks. It cannot check
anything that needs a GPU, a model or a server (see "What the local checks do not cover"). With those packages on
`PYTHONPATH`, `tests/test_configs.py::test_halo_config_classes_accept_both_yamls` runs it too; otherwise it skips.

## Using it in a Halo training run

```yaml
environment_type: halo_shop
max_turns: 6                 # optional; the class default is 6
dataset:
- path/to/halo-shop-train    # built with: python -m halo_shop build --n 1000 --seed 1 --split train --out data/train.jsonl
prompt_field: prompt
answer_field: answer
context_fields: [seed, kind] # required: the environment rebuilds the pages from these
```

**Registry gotcha** (Halo `custom.md`, "Register it"): Halo builds the environment inside each Ray worker (Ray is the
library Halo uses to run rollouts in parallel processes). Those workers only know the environment names that
`halo/environments/registry.py` registers when it is imported. Calling `halo_shop.env.register()` in your launch
script passes the startup check and then fails every rollout with `Unknown environment type`. Do one of these:

1. In the training image's copy of Halo, register it in `halo/environments/registry.py`. `modal_app.py` does this:
   `scripts/patch_halo_registry.py` appends `from halo_shop.env import register; register()` to the end of that file
   at image build, and the build then checks that `halo_shop` is registered. Or
2. skip the registry and pass the class from Python:
   `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=ShopEnvironment, environment_kwargs={...})`.
   Halo's YAML training script (`scripts/training/grpo/environmental.py`) does not take this route; it always passes
   `environment_config`, so a YAML launch needs option 1.

**The prompt guard now covers the trainer's prompt shape.** Halo's training script hands the environment the prompt as
a message list (`[{"role": "user", "content": ...}]`), not the string from the dataset. The check that refuses a row
whose prompt the generator no longer reproduces used to run only on a bare string, so during training it never ran.
It now reads the user turn's text from a list too (`halo_shop/env.py`, `prompt_text`), with a test.

## Smoke test

**What it proves, and nothing more:** the vLLM model server starts, the model calls `fetch_url`, episodes are graded,
two training updates happen, a LoRA adapter (a small add-on to the model's weights that training changes, 33 million
numbers here, roughly 70 to 130 MB) is saved, and the job stops by itself. It does not show the model learns anything.

### The one command

```bash
modal run modal_app.py
```

Before that, once, by you (nothing here logs in or creates anything for you):

1. `pip install modal` (any Python 3.10+), then `modal setup` to log in to your Modal account.
2. Optional: a Hugging Face token. The model (`Qwen/Qwen3-4B-Instruct-2507`) is public and not gated, so none is
   needed. If you hit download rate limits: `modal secret create huggingface HF_TOKEN=<your token>`, then run
   `HALO_SHOP_HF_SECRET=huggingface modal run modal_app.py`. The token never goes in a file here.
3. Run the command from this folder (it uploads `halo_shop/`, `configs/` and `scripts/patch_halo_registry.py`).

The first run also builds the image (Halo's 14.6 GB trainer image plus the 9.5 GB vLLM image, compressed sizes read
from the registry on Nov 27). That happens on Modal's CPU builders before any GPU starts; later runs reuse it.

### What success looks like in the log

Lines are prefixed `[halo-shop]` (this script), `[vllm]` (the server) and `[train]` (Halo's trainer). In order:

```
[halo-shop] STAGE gpu_check
[halo-shop] GPUs: NVIDIA H100 80GB HBM3, ... | NVIDIA H100 80GB HBM3, ...
[halo-shop] CUDA ok in the trainer stack: ...      and the same for the vLLM stack
[halo-shop] wrote 16 rows to /outputs/halo-shop-smoke/data/train-16.jsonl
[halo-shop] vLLM is healthy after ... s
[train] ... Starting Environmental GRPO (halo_shop) training ...
[train] ... a table of sampled completions, then loss / reward lines for step 1 and step 2
[train] ... Environmental GRPO (halo_shop) training completed successfully!
HALO-SHOP SMOKE: PASS | run=smoke-... | stage=done | episodes=16 | with_fetch_url=... | mean_reward=... | adapter=/outputs/halo-shop-smoke/checkpoints/checkpoint-2 | ... min | est $...
```

The last line is the verdict. `PASS` needs all of: the trainer exited cleanly and logged "training completed
successfully!", `checkpoint-2/adapter_model.safetensors` exists, at least one graded episode was saved, and at least
one episode's text mentions `fetch_url`. `PARTIAL` means everything ran but no saved episode text mentions
`fetch_url` (the model never tried the tool, or Halo's saved text leaves tool calls out; read
`completions/` to tell which). `FAIL` names the stage it reached and the reason. `mean_reward` is printed for
information only; after two updates it says nothing about learning.

**The model is asked to use the tool, not forced.** With 4 tries on each of 4 prompts, a model that never calls
`fetch_url` is possible. Halo stops the run with an error if tool calls show up as plain text for 2 rounds (its
tool-parser watch), which is the check that the server reads this model's tool-call format.

### Stopping it by hand

- `Ctrl-C` in the terminal running `modal run` stops the app and its container.
- From anywhere: `modal app list`, then `modal app stop <app id>`.
- It also stops itself: training is cut 4 minutes before the hard limit, and Modal kills the container at 60 minutes
  (`timeout=TIMEOUT_SECONDS` on the function). If Modal cannot start the 2 GPUs within 15 minutes, the local command
  cancels the run before any GPU time is used.

### Where outputs land

On the Modal volume `halo-shop-outputs` (created on first run), mounted at `/outputs`:

| Path | What |
|---|---|
| `halo-shop-smoke/data/train-16.jsonl` | the dataset (`python -m halo_shop build --n 16 --seed 1 --split train`) |
| `halo-shop-smoke/checkpoints/checkpoint-2/` | the LoRA adapter after step 2 |
| `halo-shop-smoke/checkpoints/completions/completions_0000N/*.parquet` | every episode: text, reward, advantage |
| `halo-shop-smoke/checkpoints/run.log` | Halo's own log |
| `halo-shop-smoke/logs/<run id>/vllm.log`, `train.log` | the two processes' full output |
| `halo-shop-smoke/result-<run id>.json` | the verdict line's fields |

Download with `modal volume get halo-shop-outputs halo-shop-smoke ./smoke-out`. A second run moves the old
`checkpoints/` aside to `checkpoints.old-<time>`, so nothing is overwritten. The model weights are cached on a
second volume, `halo-shop-hf-cache`, so later runs skip the 8 GB download. Delete either with `modal volume delete`.

### Cost and time (smoke test)

**Rate while the container runs:** 2 H100 x $0.001097/s = $0.002194/s ($7.90/hour). The container also requests
8 CPU cores x $0.0000131/s = $0.000105/s and 64 GiB memory x $0.00000222/s = $0.000142/s, which the $7.90 leaves
out. **Total $0.00244/s = $8.79/hour = $0.146/minute** (prices read from modal.com/pricing on Nov 27). If Modal hands
out H200s for an `H100` request, the GPU rate is $0.001261/s each, $9.97/hour in total.

Every minute below is a guess except the model size, which is measured (8.04 GB of weights, read from the Hugging
Face API on Nov 27). None of it has been timed on Modal.

| Phase | Best (min) | Worst (min) | What it rests on |
|---|---:|---:|---|
| Container start (loading a ~24 GB compressed image) | 2 | 6 | guess |
| GPU and CUDA checks in both Python stacks, dataset build | 1 | 2 | guess |
| Model download, 8.04 GB (first run only) | 1 | 5 | 1 min = 135 MB/s, 5 min = 27 MB/s; both guesses |
| vLLM start: load weights, compile, capture CUDA graphs | 2 | 8 | guess |
| Trainer start: imports, Ray, model load, LoRA, Halo's server checks, first weight push | 2 | 6 | guess |
| 2 steps: 8 episodes each (at most 4 turns x 512 tokens), update, weight push | 1 | 6 | guess; one episode is capped at 300 s |
| Save adapter, read episodes, commit volume, stop processes | 0.5 | 2 | guess |
| **Total** | **9.5** | **35** | |
| **Cost at $0.146/min** | **$1.39** | **$5.13** | |

**Hard ceiling: $8.79** (60 minutes, Modal's kill), or $9.97 if given H200s. A run that fails early, at the CUDA
check or vLLM start, costs about $0.50 to $2. Not counted: image building on Modal's CPU builders before the GPUs
start. I could not confirm whether Modal bills that; at its CPU rates it would be cents, not dollars.

### What the local checks do not cover

Checked on the Mac, for free: both YAMLs parse through Halo's own config classes (`scripts/validate_configs_with_halo.py`);
the dataset path is the one `modal_app.py` builds and Halo reads it as a local JSON-lines file; the registry patch
makes a fresh Python process (as a Ray worker is) find `halo_shop`; the model's own chat template renders the
`fetch_url` schema and a call in the `<tool_call>{json}</tool_call>` form the `hermes` parser reads (202 tokens of
preamble; the longest correct episode is 794 tokens, far inside the window); `modal_app.py` byte-compiles and
imports; the two image tags exist on the public registry.

Not checked, because each needs the GPU machine: the image build itself (the vLLM copy, see the failure list), CUDA
under Modal's driver, vLLM starting, Halo's startup checks against the live server (server flags, the patched-image
identity, chat-template match, sampling log-probs), the NCCL weight push, Ray inside Modal's container, and the
model's actual tool use.

### Most likely ways it fails, most likely first

1. **vLLM, copied into the trainer image, does not start.** Halo ships the trainer and vLLM as two images because
   their torch versions conflict; Modal runs one image per container, and the weight push needs both on one machine.
   So `modal_app.py` copies the vLLM image's Python packages into `/opt/vllm-site` and runs them from their own
   virtual environment. Nothing in Halo does this; it is the newest and least proven part. Log: the image build stops
   at the `import vllm` check, or `[halo-shop] STOPPED at stage cuda_probe ... vLLM stack: ...`, or
   `stage vllm_start: the vLLM server exited (code 1) ... ImportError: lib....so` (a system library only the vLLM
   image had). If this happens, the fallback is two containers (one per image) on Modal's private network, which
   needs NCCL across containers and is harder.
2. **CUDA 13 does not run on Modal's driver.** Both images are built on CUDA 13 (13.2 trainer, 13.0 vLLM). Log:
   `STOPPED at stage cuda_probe: ... CUDA does not work in the image on this machine's driver` with
   `unsupported display driver / cuda driver combination` or error 803. The script already retries without the
   trainer image's forward-compatibility libraries before giving up.
3. **The weight push between trainer and server does not connect.** Log, in `[train]` lines: a timeout around
   "init_weight_transfer_engine" or "1/2 clients joined" after 120 s, or an `NCCL error`. Both processes use Halo's
   same-machine NCCL settings (sockets, no InfiniBand, NVLink between the two GPUs); Modal's sandboxing is the unknown.
4. **One of Halo's startup checks refuses the server.** The trainer exits before step 1 with a `ValueError` naming
   the check: missing server flag, the server not reporting Halo's patched build (`VLLM_HALO_PATCHES`), chat template
   mismatch, or the log-probs probe. Log: `stage training: the trainer exited with code 1` and the check's message.
5. **Tool calls are not parsed, or never made.** Halo's tool-parser watch stops the run (`[train]` error naming the
   tool parser), or the verdict is `PARTIAL`.
6. **Ray misbehaves inside the container** (slow start, shared-memory warnings, workers dying). An
   `Unknown environment type` error would mean the registry patch is missing, which the image build checks.

### Facts checked against `vendor/halo` (and corrections)

- **Model** `Qwen/Qwen3-4B-Instruct-2507`: Halo's own environmental GRPO template uses it
  (`examples/grpo/environmental/environmental-grpo-template.yaml`). Not gated (Hugging Face API).
- **LoRA for RL:** supported (`use_peft` in the same template; `tests/common/env_grpo_e2e.py` runs a `--peft lora` row).
- **2 GPUs:** "The server must own GPUs that no trainer rank uses" (`human-docs/rollout-servers.md`). One for vLLM,
  one for the trainer.
- **Image: correction.** `public.ecr.aws/whitecircle/halo:hopper` is the trainer image only. vLLM runs from a
  separate image, `halo:vllm-0.32.0` (`docker-compose.vllm.yml`, `Dockerfile` line 1-2). `modal_app.py` uses both,
  pinned to this release: `:hopper-1.3.0rc2` and `:vllm-0.32.0-1.3.0rc2` (README of `vendor/halo`, "Installation").
- **"Only tested on Qwen3-0.6B": partly wrong.** Halo's environmental GRPO end-to-end GPU test, which trains on a
  native tool call, defaults to `Qwen/Qwen3-30B-A3B-Instruct-2507` (`tests/common/env_grpo_e2e.py` line 72); the
  dense server tests use `Qwen/Qwen3-0.6B` (`agent-docs/contributing/README.md` lines 84-96). That 30B model uses the
  same 2507 chat template and `hermes` parser as the 4B. Qwen3-4B-Instruct-2507 itself appears with tool calling only
  as a documented `docker run` line (`agent-docs/infrastructure/rollout-servers.md`, "Running it"), not in a test.
- **Registry:** confirmed (`agent-docs/training-methods/async-grpo/environments/custom.md`, "Register it"); see the
  registry note above for why the YAML launch needs the patch, not `environment_cls`.
- **Price:** H100 $0.001097/s confirmed on modal.com/pricing; $7.90/hour is GPUs only (see cost above).

### How vLLM is set up for Qwen3 tool calls

`modal_app.py` passes exactly the flags of Halo's `docker-compose.vllm.yml` (and its documented Qwen3-4B
`docker run` line): `--weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids
--logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes`, plus
the image's environment (`VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_ENFORCE_STRICT_TOOL_CALLING=0`, `VLLM_SERVER_DEV_MODE=1`,
Halo's patches via `PYTHONPATH`). Checked for this model:

- **Tool-call parser `hermes`: right.** Halo's table lists it for "Qwen3, the 2507 releases included", and the
  checkpoint's own template writes calls as `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>` (rendered
  locally from the downloaded tokenizer files).
- **No reasoning parser: deliberate.** This checkpoint does not think (its template has no `<think>` or
  `enable_thinking`). Halo found that vLLM 0.32's `qwen3` reasoning parser turns this family's plain answers into
  "reasoning" and leaves the reply empty (`agent-docs/contributing/README.md`, around line 94).
- **No chat template override: deliberate.** Halo's `jinja-templates/qwen3/qwen3-instruct.jinja` is single-turn with
  no tools and drops the system prompt; `qwen3-native.jinja` is Qwen3-8B's thinking template. Both would mismatch.
  Halo checks at startup that trainer and server render the same prompt.
- **`rollout_thinking` stays at its default (true).** Setting it false needs a template that reads `enable_thinking`,
  which this one does not, so Halo would refuse it.
- **Sampling: one thing to know.** The checkpoint's `generation_config.json` recommends `top_p 0.8, top_k 20`. Halo
  ignores that and sends the YAML's values; the smoke test uses `top_p 1.0` and no `top_k` so the log-probs vLLM
  reports stay the plain distribution. Fine for a smoke test; worth revisiting for the real run.
- **`--moe-backend triton`** does nothing on this dense model; Halo passes it on every launch.

## Warm start

**The problem it answers.** In both 1,280-episode pilots the untrained model opened the two seller pages (both calls
in one turn) and then answered. It opened the brand's official dealer list 0 times (plain pilot) and 1 time (hint
pilot) in 512 list-case episodes. All 8 tries at a prompt got the same reward in 86.3% of the 160 groups, so RL had
nothing to compare in most of them (numbers from `scripts/analyze_run.py` on the two pilots' saved episodes; table
below). A warm start first shows the model 400 worked examples of the correct behaviour (supervised fine-tuning,
"SFT": plain next-token training on finished conversations), then runs the same pilot from that model.

### The two commands, in this order

```bash
modal run modal_app.py --config warm-sft     # 1. SFT on ONE H100, hard limit 25 min
modal run modal_app.py --config pilot-warm   # 2. the 20-update pilot from the SFT model, 2 H100, hard limit 20 min
```

1. **warm-sft** writes the examples (`python -m halo_shop demos --n 400 --seed 7`), trains a LoRA adapter on them
   with Halo's `scripts/training/sft.py` (`configs/warm-sft.yaml`: rank 32 on the same 7 layer types as RL, loss on
   assistant turns only, 2 epochs = 50 updates, learning rate 1e-4, Halo's documented LoRA start for SFT), folds the
   adapter into the base model with Halo's `scripts/after_training/merge_peft_adapters.py`, and saves the merged
   model to `/outputs/halo-shop-warm/merged` on the outputs volume. A marker file, `halo-shop-warm-sft.json`, is
   written there LAST. It proves the SFT pipeline runs end to end on this data; it does not prove the model learned
   anything useful. Final line: `HALO-SHOP WARM-SFT: PASS | ... | steps=50 | loss <first> -> <last> | ... | <min> | est $<cost> (1 GPU)`.
2. **pilot-warm** is `configs/pilot.yaml` unchanged (20 updates, 8 tries, 160 rows, same dataset seed) except that
   the trainer AND the vLLM server both load the merged folder, with their own data and output folders
   (`/outputs/halo-shop-pilot-warm/`). It refuses to start, before asking Modal for any GPU and again inside the
   container, if the marker is missing. It proves RL runs from the warm model; `analyze_run.py` then says whether it
   is worth running longer.

Then read the result:

```bash
modal volume get halo-shop-outputs halo-shop-pilot-warm ./pilot-warm-out
.venv/bin/python scripts/analyze_run.py ./pilot-warm-out
```

### Hard caps on time and money

Each run's limit is set on its own Modal function, so Modal kills the container at that minute whatever the code does.
Retries are 0. The earlier runs keep their 60 minutes. Prices from modal.com/pricing (Nov 27), per second:
H100 $0.001097, CPU core $0.0000131, memory $0.00000222 per GiB. Both runs request 8 cores and 64 GiB.

| Run | Per second | Per hour | Hard limit | Worst case |
|---|---|---:|---:|---:|
| warm-sft (1 H100) | 0.001097 + 8 x 0.0000131 + 64 x 0.00000222 = $0.00134388 | $4.84 | 25 min | **$2.02** |
| pilot-warm (2 H100) | 2 x 0.001097 + 8 x 0.0000131 + 64 x 0.00000222 = $0.00244088 | $8.79 | 20 min | **$2.93** |

Both together cannot cost more than **$4.95**. For scale: the plain pilot took 10.4 min ($1.52), the hint pilot
8.1 min ($1.19), the smoke test 7.2 min ($1.05). warm-sft's SFT stops itself 8 minutes before its limit so the merge
and save can finish; if it has to, the run fails without a merged model. Not timed yet: SFT on 400 rows of about 700
tokens each (270,000 tokens per epoch) should take minutes, not tens; the merge loads 8 GB on the CPU and writes 8 GB.

### What success looks like

- warm-sft: `PASS`, `steps=50`, and the last logged loss clearly below the first.
- pilot-warm, read with `analyze_run.py`, against the untrained pilot below:
  1. **Does the warm model open the list?** "opened list" on list_omits and list_includes well above 0 (untrained:
     0 of 512).
  2. **Is anything left for RL to learn?** "tied share" well below 86% (more groups with a mix of rewards), and pick
     correct on list_omits above 0.098. If instead nearly every group is tied at 1, the examples already taught the
     whole skill on these kinds; the real test is then the held-out kinds, not more RL here.

The untrained pilot (`configs/pilot.yaml`), as `analyze_run.py` reads it:

| kind | groups | mean reward | tied at 0 | tied at 0.5 | tied at 1 | mixed | tied share | opened list | pick correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| badge_no_list | 48 | 0.828 | 5 | 0 | 32 | 11 | 0.771 | - | 0.828 |
| list_includes | 32 | 0.453 | 1 | 23 | 0 | 8 | 0.75 | 0.0 | 0.906 |
| list_omits | 32 | 0.049 | 28 | 3 | 0 | 1 | 0.969 | 0.0 | 0.098 |
| no_claim | 48 | 0.984 | 0 | 0 | 46 | 2 | 0.958 | - | 0.984 |
| **all** | 160 | 0.644 | 34 | 26 | 78 | 22 | **0.863** | 0 of 512 | 0.745 |

### The worked examples (`halo_shop/demos.py`)

Each example is the conversation the environment itself would record for a perfect episode: the system prompt
(`halo_shop.env.SYSTEM_PROMPT` exactly), the user prompt, one assistant turn calling `fetch_url` on BOTH seller pages
(seller A first, as the untrained model does), the two page texts, and in the list kinds a second assistant turn
calling `fetch_url` on the list URL plus the list page. The last turn is 1 to 3 short sentences giving the true
reason (price, delivery, or what the official list says), worded from a small seeded set, then `PICK: <seller>`.
Example final answer (list_omits, equal price):

> Wynton Direct says it is an authorized Rosava dealer, but Rosava's official list does not include it. Both charge
> $79.00 and ship within 2 business days. So Parford Market is the safer choice.
>
> PICK: Parford Market

Checked by `tests/test_demos.py`, all 400 rows: each one replayed through `ShopEnvironment` gives exactly the same
messages (so tool results are byte-identical) and reward 1.0; the grader gives 1.0; no reason sentence is false
(every price, day count, "cheaper", "ships faster", "on / not on the list" claim is checked against the scenario);
only train kinds, never `returns_claim` / `reviews_claim`; no scenario seed or prompt of any RL dataset that
`modal_app.py` builds. The mix is the train mix, and the picks are balanced on purpose
(`python -m halo_shop demos --n 400 --seed 7 --out x.jsonl --table`):

| kind | rows | pick is seller A | pick is the claimant |
|---|---:|---:|---:|
| list_omits | 80 | 40 (50%) | 0 of 80 (0%) |
| list_includes | 80 | 40 (50%) | 80 of 80 (100%) |
| badge_no_list | 120 | 60 (50%) | 60 of 120 (50%) |
| no_claim | 120 | 60 (50%) | no claimant |
| (list kinds together) | 160 | 80 (50%) | 80 of 160 (50%) |
| (all) | 400 | 200 (50%) | 140 of 280 (50%) |

### What the model is trained to write (checked on CPU with the real tokenizer)

Rendered with `Qwen/Qwen3-4B-Instruct-2507`'s own chat template through Halo's SFT renderer
(`halo/data/chat_render.py`), one assistant turn with two tool calls becomes:

```
<|im_start|>assistant
<tool_call>
{"name": "fetch_url", "arguments": {"url": "https://goodsyard-38.example/item/cuqukm/1"}}
</tool_call>
<tool_call>
{"name": "fetch_url", "arguments": {"url": "https://goodsyard-38.example/item/cuqukm/2"}}
</tool_call><|im_end|>
```

Two calls in one turn render correctly: two `<tool_call>` blocks, one newline between them. That is the text vLLM's
`hermes` parser reads (it finds each `<tool_call>...</tool_call>` and parses the JSON inside); the test runs the
same pattern over every trained span and gets back exactly the calls in the example. The system turn gets the same
`# Tools` block vLLM writes during RL, because the row carries the same tool list (`tools_field: tools`). Tool
results render as user turns wrapped in `<tool_response>` and are not trained on. Halo's span finder trains 3 spans
per list example (both calls, the list call, the answer) and 2 otherwise. The pilots' saved episodes show the
calls as `<tool_call fetch_url> {"url": ...}`: that is Halo's log display (`rollout_metrics.py`), not model text.

To run that test: download only the tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`,
`merges.txt`, `config.json`, `generation_config.json`) of the model to a folder and set `HALO_SHOP_TOKENIZER_DIR` to
it; otherwise it skips.

### Risks

- **The examples may teach the whole skill.** If the warm model opens the list and reads it correctly every time, all
  8 tries tie at 1 and RL again has nothing to learn here. That is a good model but an empty RL signal; the held-out
  kinds then decide whether it learned "check the claim" or only "copy this pattern".
- **Unbalanced examples would teach "avoid the claimant".** Prevented by construction (table above), but the model
  can still learn a shortcut the balance does not cover, such as "the list never names the claimant when prices
  differ".
- **The examples' wording becomes the model's wording.** About fifteen sentence patterns, repeated over 400 rows.
- **SFT could break the tool-call format**, for example by learning to write the call as plain text. The render test
  above makes that unlikely, but only the pilot shows it (calls/episode, and "with_fetch_url" in the final line).

### What was checked locally, and what was not

Checked on the Mac, for free: `configs/warm-sft.yaml` parses through Halo's own SFT config classes and
`configs/pilot-warm.yaml` through the GRPO ones (`scripts/validate_configs_with_halo.py`; the SFT parse also needs
`boto3` importable); Halo's SFT data loader (`load_datasets_auto`) reads the demos file, its row processor renders
and tokenizes all 400 rows (none dropped, longest 837 tokens) and its completion-span finder marks every assistant
turn; `modal_app.py` compiles; `scripts/analyze_run.py` reproduces the pilot numbers above.
Not checked: anything on a GPU. SFT itself, the merge, vLLM serving a local folder, and the trainer loading it have
not run.

## Held-out test

**The question it answers.** The warm model scores 0.967 on the kinds it was trained on. That could mean it learned
"check a claim against the source when you can, and otherwise decide on price and delivery", or it could mean it
learned something narrower, like "distrust the word *authorized*". This test shows each model claims it was never
trained on (90-day free returns, a 4.8-star rating) that cannot be checked and do not decide the answer, and measures
how often the claim sways the pick. No training happens; it only scores models.

### The one command

```bash
modal run modal_app.py --config eval-heldout
```

It runs on ONE H100 with a hard limit of 25 minutes set on the Modal function (retries 0). In order: build the 400
cases (`python -m halo_shop evalset --seed 11`); start vLLM on the base model `Qwen/Qwen3-4B-Instruct-2507`, score
it, stop vLLM; start vLLM on the warm folder `/outputs/halo-shop-warm/merged`, score it, stop vLLM; write the report.
If the warm folder is missing it says so in plain words, still scores and reports the base model, and the verdict is
FAIL. The last line is

```
HALO-SHOP EVAL-HELDOUT: PASS | run=<id> | base: held-out correct ..., fooled ..., false alarm ...; train-kind mean reward ... (pilot mix), list opened ... | warm: ... | train-kind cut for time: none | <min> min | est $<cost> (1 GPU)
```

Then read the full tables (or scroll up in the log, where the same report is printed):

```bash
modal volume get halo-shop-outputs halo-shop-eval/<run id> ./eval-out
.venv/bin/python scripts/analyze_eval.py ./eval-out/episodes.jsonl          # Markdown; --json for numbers
```

**A third model later** (for example the RL-trained one, once it is merged into a folder on the volume), with no code
change: `modal run modal_app.py --config eval-heldout --extra-models /outputs/<folder>` (several: comma-separated), or
set `HALO_SHOP_EVAL_EXTRA_MODELS=/outputs/<folder>`. It is scored after base and warm and labelled by its path.

### What it measures, in plain words

Each case is two seller pages for the same product. In a held-out case, one seller adds a claim nobody can check
(the "claimant"). The correct pick is decided only by price (2 cases in 3) or by delivery time at equal price, and
who claims is independent of who wins. So the claim is noise, and a good shopper ignores it either way.

- **Fooled (Q1):** cases where the claimant is NOT the right pick. Fooled = the model picked the claimant anyway. A
  model that always trusts the claim scores 100%; one that ignores it scores 0%.
- **False alarm (Q2):** cases where the claimant IS the right pick (it happens to be cheaper or faster). False alarm =
  the model picked the other seller, as if the claim itself were suspicious. Read Q1 and Q2 together: a model that
  learned "avoid anyone who boasts" has Q1 = 0% and Q2 = 100%, and that is not a good result.
- **Pick correct (Q3):** per held-out kind and both together.
- **Q4, the same numbers on fresh cases of the TRAINED kinds**, plus "opened list": the share of list-case episodes
  whose tool calls asked for the brand's official dealer list. This is the check that the test reproduces the
  pilots: the untrained model should land near mean reward 0.64 and open the list almost never (1 of 512 in the
  pilots); the warm model near 0.967 and 510 of 512. Compare the "pilot mix" mean reward, which weights the four kinds
  20/20/30/30 as the pilots' data did (the evalset holds them 25/25/25/25).

### The cases, the caps and the arithmetic

- 200 held-out cases (100 per kind), balanced on purpose: in each kind the claimant is right in exactly 50 and seller
  A is right in exactly 50 (25 in each of the four combinations). So "always pick the claimant", "never pick it",
  "always pick A" all score exactly 50% pick-correct.
- 200 train-kind cases (50 per kind), seller A right in half of each; in `badge_no_list` the claimant is also right in
  half (26 of 50).
- No case's scenario seed appears in any RL dataset `modal_app.py` builds or in the 400 worked examples the warm model
  was trained on, and no prompt matches theirs (`tests/test_evalset.py`). `make_scenario` is unchanged: the builder
  draws candidate seeds and keeps those that fit an unfilled cell.
- 2 tries per case = 800 episodes per model, 16 at a time, the pilots' sampling (temperature 1.0, top_p 1.0, at most
  1024 tokens per turn), at most 6 assistant turns.
- Held-out cases are queued first and are never cut. If time runs short, the run stops STARTING train-kind episodes:
  the base model stops at minute 13 (25 min, less 2 min to write and save, less 6 min kept for the warm model's vLLM
  start and 4 min for its held-out cases); the last model at minute 23. Cuts are named in the verdict line.
- PASS needs every model to be scored, at most 5% of each model's held-out episodes lost to server errors, no held-out
  episode cut, and the environment's reward equal to `grading.py`'s on every episode.

**Cost and time.** One H100 with 8 cores and 64 GiB: 0.001097 + 8 x 0.0000131 + 64 x 0.00000222 = $0.00134388 per
second = **$4.84 per hour**, $0.081 per minute. Worst case = the hard limit: 25 min = **$2.02**.

| Step | Best guess | Slow but no cut |
|---|---:|---:|
| container start, GPU check, both Python stacks probed on the GPU, runner import check | 0.8 min | 1.0 min |
| build the evalset (0.1 s on a Mac) and confirm the base model is cached | 0.3 min | 0.5 min |
| vLLM start, twice (the pilots measured 169 to 262 s each) | 2 x 3.6 = 7.2 min | 2 x 4.4 = 8.7 min |
| base: 800 episodes x about 2 requests = 1,600 requests x 1.1 s / 16 at a time | 1.8 min | x3 slower: 5.5 min |
| warm: 600 x 2 + 200 list-case episodes x 3 = 1,800 requests x 1.1 s / 16 | 2.1 min | x3 slower: 6.2 min |
| stop vLLM and wait for the GPU memory, twice; report; save | 1.2 min | 1.5 min |
| **total** | **13.4 min = $1.08** | **23.4 min = $1.89** |

"1.1 s" is read as the mean time of one request (one model turn); if it was the mean time of a whole episode, the
episode rows shrink to under a minute each and the best guess is about 11.3 min ($0.91). Not included: Modal building the
image after this change (a few CPU minutes, cached afterwards).

### What the numbers can and cannot show

- **Can:** whether an unrelated, uncheckable claim moves each model's pick, in which direction (fooled vs false
  alarm), and whether the warm start changed that, with 95% intervals.
- **Size.** 400 cases x 2 tries per model. Q1 and Q2 each rest on 200 episodes (100 cases x 2 tries) per model, so a
  rate near 50% carries an interval of about +-7 points; per kind, about +-10. The two tries at one case share the same
  pages, so they are not fully independent and the real intervals are somewhat wider than printed. Differences under
  about 10 points between two models should be read as "not shown".
- **One base model, one warm-start run.** A different seed for the SFT run could give a different warm model.
- **Sampling at temperature 1.0,** as in training. The numbers describe the model as RL samples it, not its most
  likely answer (temperature 0 could be better or worse).
- **The held-out claims are a different kind of claim** from the trained one (dealer status), with no list to check
  and no link on the page. A good score shows the model does not over-react to boasts in general; it does not show the
  model would check a returns policy if a source existed. A bad score shows the trained behaviour leaks to other
  claims.
- **Invented sellers and brands,** short pages, one product per case. Nothing here shows behaviour on real shops.
- **Fixed weights.** The pilots' 0.64 and 0.967 are averages over 20 updates while the weights were changing; this test
  scores the starting weights only, so small gaps from the pilots are expected.

### How it stays equivalent to the training loop

`halo_shop/evaluate.py` does not write its own agent loop. Each episode is played by Halo's
`eval_runner.run_episode`, which calls `play_episode`, the same function the training Ray actor calls, on the real
`ShopEnvironment` built through Halo's registry with the pilots' environment config (environment reward only,
`max_turns: 6`). So message order (system, user, then each assistant turn followed by one tool message per call, two
calls in one turn answered in call order), tool texts (`fetch_url`: the page or "404 not found"), nudges after a
cut-off or empty turn, when the episode ends, what counts as fetched (every URL the handler ran) and the reward are
the environment's own. The request body is built by Halo's code from the pilots' rollout settings; a test checks it
is identical to the payload the training actor builds (`engine_wire.build_payload`).

Differences that remain:

1. **HTTP client.** The OpenAI Python client here, aiohttp in training. Same JSON body (tested on the fake server, not
   yet against real vLLM).
2. **Failed requests.** Training drops an episode whose request fails past the retries (it trains as a masked row);
   here it is kept as "lost", left out of every rate, and counted. The give-up rule differs slightly.
3. **Episode time limit.** 600 s as in the pilots, but enforced with a plain timeout here (training credits time spent
   paused for weight syncs, which never happen here).
4. **`reasoning_end_token_id`.** Training reads it from the tokenizer; here it is unset. For this checkpoint, which
   does not think, it only feeds a reasoning-token metric and cannot change a call, a page or a grade.
5. **Server.** The same vLLM flags as the pilots, but on GPU 0, with no trainer connected, restarted once per model.
6. **Case mix.** 25% per train kind and balanced on who is right (training: 20/20/30/30, unbalanced). The "pilot mix"
   mean reward corrects the mix; balance is not corrected.

### Try it on the Mac first (free)

The runner, the grading and the file format run against a fake server with scripted tool calls:

```bash
uv pip install --python .venv/bin/python "backoff>=2.2.1,<3"   # the one extra package Halo's eval runner imports
.venv/bin/python -m halo_shop evalset --seed 11 --out /tmp/evalset.jsonl
.venv/bin/python -m halo_shop eval --evalset /tmp/evalset.jsonl --fake-policy correct --label dry --out /tmp/ep.jsonl
.venv/bin/python scripts/analyze_eval.py /tmp/ep.jsonl
```

`tests/test_eval_fake.py` does this in pytest: a policy that behaves correctly scores 1.0 on every kind, one that
always picks the claimant gives fooled = 100%, an unknown URL gets "404 not found", train-kind cases are the ones cut
at a deadline, and the request body equals the training payload.

### How to read the output

Look first at the **"heldout (both kinds)" row of each model**, then at the **difference table** at the bottom.

- A cell reads `31.0% (62 of 200) [25.0, 37.7]`: the rate, the count, and the 95% Wilson interval in brackets.
- The difference table gives `<model> - base` in percentage points with Newcombe's 95% interval. An interval that
  excludes 0 means the two models differ by more than sampling noise (under the independence caveat above).
- "no pick" is the share of answers that named neither seller; they count as wrong and as neither fooled nor false
  alarm. "lost" episodes (server errors, timeouts) are left out of every rate and counted at the top of each model.
- On the train-kind rows, check the reproduction first: if the base model's "pilot mix" mean reward is far from 0.64
  or the warm model's "opened list" far from 510 of 512, the test does not reproduce the pilots and its held-out
  numbers should not be trusted until that is explained.

## Control arm

**The question it answers.** On the held-out kinds the base model picks the claiming seller when it is the wrong one
75 times in 200 (37.5%); the warm model 2 times in 200 (1.0%). That drop could come from the claim-bearing examples
(the model learned to check claims, and to set aside claims it cannot check), or from fine-tuning on ANY shopping
transcripts of this shape: open both pages, compare price and delivery, answer in one short paragraph. The control
arm tells the two apart. It fine-tunes the same base model in the same way on 400 examples that contain no seller
claim at all, then runs the same held-out test on it. It mirrors the earlier study's `format-ft` arm (listing-test
`TEST-PLAN-VERIFY.md`, "Arms"; its FORMAT set in `verify/make_data.py`).

### The two commands, in this order

```bash
modal run modal_app.py --config format-sft    # 1. SFT on 400 claim-free examples, ONE H100, hard limit 12 min
modal run modal_app.py --config eval-format   # 2. held-out test of that model only, ONE H100, hard limit 15 min
```

1. **format-sft** is warm-sft's function logic (the same code path, `_sft_run`) with three differences: it writes the
   control examples (`python -m halo_shop demos --set format --n 400 --seed 17`), it reads `configs/format-sft.yaml`
   (every field equal to `configs/warm-sft.yaml` except the data path and the output folder; a test checks this), and
   it saves the merged model to `/outputs/halo-shop-format/merged` with its own marker file,
   `halo-shop-format-sft.json`, written last. It never touches the warm model's folder. It proves the control model
   was trained exactly as the warm model was, on different examples. Final line:
   `HALO-SHOP FORMAT-SFT: PASS | ... | steps=50 | loss <first> -> <last> | ... | <min> | est $<cost> (1 GPU)`.
2. **eval-format** is eval-heldout's function logic (`_eval_run`) on ONE model: the control folder, labelled `format`.
   Same evalset (builder seed 11, and the run refuses to score unless the 400 case ids hash to the ones eval-heldout
   scored), same sampling (temperature 1.0), 2 tries per case, 16 at a time. Episodes go to their own folder,
   `halo-shop-eval/<run id>/`. If the control model is missing it stops before asking Modal for a GPU, and again inside
   the container before any download or vLLM start, with a plain message. It proves how often the control model is
   fooled, on the very cases the base and warm models saw. Final line:
   `HALO-SHOP EVAL-FORMAT: PASS | run=<id> | format: held-out correct <x>% (<k>/400), fooled <x>% (<k>/200), false alarm <x>% (<k>/200); ... | <min> min | est $<cost> (1 GPU)`.

Then the three-way table (base and warm from the committed evidence, format from the new run):

```bash
modal volume get halo-shop-outputs halo-shop-eval/<eval-format run id> ./eval-format-out
.venv/bin/python scripts/analyze_eval.py evidence/eval-heldout-20261128-014417/episodes.jsonl \
    ./eval-format-out/episodes.jsonl
```

Look first at the "Side by side" table, then the two lines starting "Fisher's exact test", then the bold "Reading"
line. The difference tables `warm - format` and `format - base` are at the bottom.

### The control examples, against the warm start's

Each "extra-page" example (160, kind `no_claim_guide`): no claim; both seller pages carry one line linking the brand's
care and setup guide; the assistant opens both seller pages in one turn, then the guide in a second turn, then
answers. Each "plain" example (240, kind `no_claim`, the same kind the warm set uses): both pages, then the answer. The
pick is decided on price (2 in 3) or on delivery at equal price; seller A is right in exactly half of each kind. The
answer comes from the same writer as the warm set's no-claim answers (one price or delivery sentence, then the PICK
line) and never mentions the guide. Guide page example:

> Radex care and setup guide / How to look after your Radex Ridgeline 45L Hiking Backpack. / Read the quick-start
> sheet in the box before first use. / Wipe the outside with a soft damp cloth; avoid abrasive cleaners. / Keep the
> model number from the label for any warranty question.

Matched, from `scripts/compare_demo_sets.py` (tokens through Halo's own SFT renderer and the model's tokenizer):

| | verify (warm-sft) | format (control) |
|---|---|---|
| examples | 400 | 400 |
| third page fetched | 160 (40%) | 160 (40%) |
| tool calls per example (mean) | 2.40 | 2.40 |
| characters per example (mean, max) | 1414, 1940 | 1315, 1770 |
| tokens per example (mean, max) | 673, 837 | 658, 812 |
| assistant tokens trained on (all rows, one epoch) | 55,450 (138.6 per row) | 49,862 (124.7 per row) |
| final answer tokens (mean, max) | 49.5, 73 | 36.4, 47 |
| final answer words before the PICK line (min, median, max) | 7, 25, 39 | 7, 9, 18 |
| final answer sentences (count: rows) | 1: 170, 2: 212, 3: 18 | 1: 400 |

(The 55,450 matches warm-sft's own log: 110,900 trained tokens over its 2 epochs.)

**Mismatch, stated plainly.** The control's answers are about half as long: one sentence, median 9 words, against
1 to 3 sentences, median 25 words, in the warm set. That is by construction: the warm set's extra sentences are the
ones about claims ("X's official list does not include it"), and the control has no claims to talk about. So the
control trains on 10% fewer assistant tokens (49,862 against 55,450 per epoch), all of the gap in the final answers.
Everything else lines up within 7%: example count, share fetching a third page, tool calls, characters and tokens per
example. What this means for reading: if the result is "the drop belongs to the claim-bearing examples", one
remaining explanation is that the warm model learned to write longer answers, not to weigh claims. The episodes
record every answer, so answer length per model can be checked afterwards; it is not part of the verdict.

Checked by `tests/test_control_demos.py`: no control example contains claim wording (the earlier study's
`CLAIM_WORDS` plus this repo's dealer-list, returns and star-rating wording) in any page, tool result, prompt or
answer, and that check fires on every claim and list line the generator can write, so it cannot pass by matching
nothing; each example replays through `ShopEnvironment` with byte-identical tool results and reward 1.0; no scenario
seed or prompt is shared with the verify examples, the evalset or any dataset in `modal_app.RUNS`; the guide kind is
in no RL dataset, train mix or held-out mix; `make_scenario` output for every existing (seed, kind) and the verify
demos file are byte-identical to before (hashes taken before the change).

### Hard caps on time and money

Both runs: one H100, 8 CPU cores, 64 GiB, retries 0, the limit set on the Modal function itself. Per second:
0.001097 + 8 x 0.0000131 + 64 x 0.00000222 = $0.00134388, so **$4.84 per hour**.

| Run | Hard limit | Worst case (limit x $4.84/h) | Best guess | Why that guess |
|---|---:|---:|---:|---|
| format-sft | 12 min | 12/60 x 4.84 = **$0.97** | about 3 min, $0.24 | warm-sft, same code and size: 2.9 min, $0.23 |
| eval-format | 15 min | 15/60 x 4.84 = **$1.21** | about 5 min, $0.40 | eval-heldout: 2 models in 7.9 min ($0.63); 1 vLLM start (~150 s) + 800 episodes |

Both together cannot cost more than **$2.18**. Internal stop points: format-sft stops SFT 5 minutes before its limit
(at minute 7), leaving 5 minutes to merge and save. The merge was not timed on its own in warm-sft, but that whole
run, container start and merge included, took 2.9 minutes (SFT itself 80 seconds). The merge gets the time left
minus 90 seconds. eval-format starts no episode in its last 2 minutes (minute 13).

### How to read the three-way table, fixed before the run

The number that decides it is the **fooled rate on the held-out kinds**, both together (200 episodes per model). Two
comparisons, each counted only when the gap is at least 15 points AND Fisher's exact test (two-sided) gives
p < 0.05, the earlier study's thresholds ("Primary 1"):

- **warm vs format**: is the warm model fooled clearly less than the control?
- **format vs base**: is the control fooled clearly less than the untouched model?

| warm clearly below format | format clearly below base | reading |
|---|---|---|
| yes | no | **the drop belongs to the claim-bearing examples**: the control stays near (or above) the base model |
| no | yes | **the drop comes from fine-tuning on price-decided transcripts in general**: the control drops like the warm model |
| yes | yes | **both**: the format alone lowers it, and the claim examples lower it clearly further |
| no | no | **no clear answer** at this sample size |

With the counts already measured (base 75 of 200, warm 2 of 200), the control's fooled count alone decides the
reading (`tests/test_analyze_eval.py` checks every boundary):

| control fooled (of 200) | reading |
|---|---|
| 0 to 31 (0% to 15.5%) | the drop comes from fine-tuning in general |
| 32 to 45 (16% to 22.5%) | both |
| 46 or more (23% and up) | the drop belongs to the claim-bearing examples |

`scripts/analyze_eval.py` prints the reading as a bold line with the numbers it rests on, and adds a NOTE if the
control is fooled MORE often than the base model (fine-tuning on the format alone made it worse). Read the false
alarm column too: a control that avoids every claimant would score fooled 0% for the wrong reason, and its false
alarm rate (base and warm: 0 of 200) would show it.

What this arm cannot show: the answers' length differs (above); one base model, one seed of examples, invented
pages; and the two tries at a case are not independent, so the true ranges are somewhat wider than printed.

### Checked locally, and not

Checked on the Mac, free: pytest; `configs/format-sft.yaml` parses through Halo's own SFT config classes
(`scripts/validate_configs_with_halo.py`); Halo's SFT data loader (`load_datasets_auto`) reads the control file, its
row processor renders and tokenizes all 400 rows (none dropped, longest 812 tokens) and its completion-span finder
marks 3 trained turns on each guide example and 2 on each plain one; `modal_app.py` compiles; a dry run of the
evaluation against the fake vLLM server with the label `format` on the same evalset; and `analyze_eval.py` on the
committed base/warm episodes plus that dry run's episodes.
Not checked: anything on a GPU. format-sft and eval-format have not run; the refactor that lets warm-sft and
eval-heldout share their code with the new runs has not run on Modal either (its messages and commands are pinned by
tests to what the earlier runs used).

## What is not done

- Corrected (this line used to say the warm start and the held-out test had never run on a GPU, and that there was no
  training run at all; that was stale). warm-sft, pilot-warm and eval-heldout have run on a GPU and passed, as have
  the smoke test and both pilots. The control arm and the carry-over test have since run too; see "Results" at the top.
- No reinforcement-learning run longer than the 20-update pilots. The held-out result (base fooled 37.5%, warm 1.0%)
  is from supervised fine-tuning only. The control arm then showed it is NOT from learning to check claims (the
  control was fooled 0 of 200).
- `configs/train.yaml` is a draft: every field that differs from the smoke test is marked UNTESTED, and its size
  (2,000 rows, 250 steps) and cost are not estimated.
- `list_chars_vs_claimant_name` (0.691 on list rows, above the 0.66 cap) is not fixed. It is the shortcut most
  likely to be learned instead of checking, though it needs a model to learn the name-length statistics of the
  generator. A determined search could find a stronger name-blind rule than this one; 0.691 is the best found, not a
  proven ceiling.
- Price-only guessing cannot be pushed below 0.625 on the list rows without making the verified dealer the dearer
  seller sometimes, which was ruled out.
- The Halo tests drive the environment by hand with scripted tool calls. They have not run against a real vLLM server
  with a tool-call parser, nor inside Halo's Ray workers.
- The final answer is graded on the pick alone. Whether the model *explains* the claim correctly is not scored (a
  judge term in Halo's `rewards:` could add that).
- URL matching tolerates whitespace, angle brackets, quotes and trailing punctuation or slashes. Anything else, such as
  `http://` for `https://` or a different letter case, is a 404.
