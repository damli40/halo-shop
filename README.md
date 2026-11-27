# halo-shop

A training environment for [Halo](https://github.com/whitecircle/halo), an open-source framework for post-training
language models with reinforcement learning (the model tries a task many times and is nudged towards the attempts
that scored well).

The task: a user gives a small model two links to the same product from two sellers and asks which one to buy from.
The model can open pages with one tool, `fetch_url`. Sometimes one seller says it is an "authorized dealer" and links
the brand's official dealer list. The model is rewarded for recommending the right seller, and in those cases for
actually opening the list to check the claim.

This is the first, CPU-only piece. There is no training run and no GPU work here.

## What is in it

| File | What it does | Needs Halo? |
|---|---|---|
| `halo_shop/scenarios.py` | Builds one scenario from a seed: product, two sellers, their page texts, maybe an official dealer list, and the correct pick, decided by code. Also builds dataset rows. | no |
| `halo_shop/grading.py` | The reward rule: reads the answer's `PICK:` line and returns 0, 0.5 or 1. | no |
| `halo_shop/baselines.py` | "Lazy" shortcut policies (always pick seller A, always pick the cheaper one, and so on) used to check that the reward cannot be farmed. | no |
| `halo_shop/env.py` | The Halo adapter: `ShopEnvironment`, built on Halo's `NativeToolUseEnvironment`, with the `fetch_url` tool. | yes |
| `samples/train-20.jsonl`, `samples/heldout-20.jsonl` | 20 example rows each, with the page texts added so a person can read them. | - |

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

`halo.configs.grpo_environmental` still cannot be imported this way (it pulls in Triton kernels), so the adapter tests
build the environment config dict by hand. It is the same dict `EnvironmentConfig(...).to_env_config()` returns.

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

1. In the training image's copy of Halo, add to `_register_builtins()` in `halo/environments/registry.py`:
   `register_environment("halo_shop", lambda c: ShopEnvironment(**c))` (with the import), or
2. skip the registry and pass the class from Python:
   `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=ShopEnvironment, environment_kwargs={...})`.

## What is not done

- No training run, no GPU, no served model. Nothing here shows a model can learn this. It only shows the environment
  grades fixed answers correctly.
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
