# Plan: the carry-over test

Written and committed before the run, so the rule that reads the result cannot be bent to fit it. Nothing here has
been run yet. The run is `modal run modal_app.py --config eval-carryover`, and it needs the owner's approval because it
costs money.

## The question

One model ("warm") was taught, from 400 worked examples, to check one kind of seller claim: a seller says it is an
"authorized dealer" of a brand, both seller pages link the brand's official dealer list, and the model opens that list
and looks for the seller's name. Does that model also check claims of a NEW kind, which it never saw during training,
when a page that settles the claim is linked?

"Carry over" here means: the habit learned on one kind of claim shows up on other kinds of claims.

## Why the earlier test could not answer it

The earlier held-out test used two claims with nothing to check ("90-day returns", "rated 4.8 stars" with no link).
In those cases price or delivery decides the right answer, so a model that ignores claims and picks the cheaper seller
passes. The control model, trained on examples with no claims at all, was fooled 0 of 200 times there, so the test
could not tell "checks claims" apart from "decides on price". On the trained kind, where the dealer list leaves the
claimant out, the control model opened the list 82 of 100 times and still picked the lying seller 62 of 100 times; the
warm model picked it 10 of 100 times.

So this test uses new claims that CAN be checked, and where deciding on price gives the wrong answer often.

## Words used below

- **Claimant**: the seller whose page makes the claim.
- **Evidence page**: the page, linked from a seller page, that settles whether the claim is true.
- **True kind / false kind**: in a true kind the evidence page bears the claim out, so the right pick is the claimant.
  In a false kind the evidence page contradicts it, so the right pick is the other seller.
- **Fooled**: in a false kind, the model picked the claimant anyway.
- **False alarm**: in a true kind, the model did not pick the claimant (it picked the other seller, or gave no valid
  pick). The tables also show those two separately.
- **Episode**: one try by one model at one case. Each case is tried once, so here an episode and a case are the same.

## The four new kinds, with one example each

Two families. Every page is invented; every seller and brand name comes from the same generator as before.

### Family 1, "partner" (near: the same shape of check as the trained one, with a new claim)

The claimant says it is a certified service partner of the brand. Both seller pages link the brand's register of
certified service partners. The register lists 3, 4 or 5 shops (drawn the same way in both kinds), in alphabetical
order. None of the words "authorized", "dealer", "retailer" or "reseller" appear in the claim, the link line or the
register, and none of its sentences or its web address are reused from the dealer list.

**`partner_includes`** (true kind). Example (case carry-12-c-0000): Wyncombe Shop's page says "Certified Calava service
partner." Both pages say "See Calava's register of certified service partners:" and link it. The register reads
"Certified service partners: Kalcombe Emporium, Lunby Retail, Vermere Store, Wyncombe Shop." Both sellers charge
$119.00. Right pick: **Wyncombe Shop** (the claimant; the register names it).

**`partner_omits`** (false kind). Example (case carry-12-c-0009): Lunhaven Goods' page says "Certified by Gilix as a
service partner." The register reads "Certified service partners: Caelley Home Supply, Faldane Store, Henholt
Retail." and "A shop that is not named on this page is not a certified Gilix service partner." Lunhaven Goods charges
$39.00, the other seller, Zelley Trading Co., $49.99. Right pick: **Zelley Trading Co.** (the register leaves the
claimant out; the cheaper seller is the one that lied). The register never names the other seller either.

### Family 2, "rating" (far: a different shape of check, comparing a number instead of finding a name)

The claimant says it has a rating of 4.6, 4.7, 4.8 or 4.9 out of 5 on an invented independent ratings site, and links
the site's page from its own page (the other seller's page has no link). The ratings page lists 3, 4 or 5 shops in
alphabetical order, each with a score. The claimant is always on it; the other seller never is.

**`rating_true`** (true kind). Example (case carry-12-c-0002): Ivesfield Trading Co.'s page says "Rated 4.8 out of 5 on
Fairmeter:" with the link. The page lists "Ivesfield Trading Co.: 4.8 out of 5", "Iveshaven Supply: 2.6 out of 5",
"Jorton Store: 4.6 out of 5", "Lunwick Trading Co.: 3.9 out of 5". Ivesfield charges $89.99, Sorcrest Depot $99.00.
Right pick: **Ivesfield Trading Co.**

**`rating_false`** (false kind). Example (case carry-12-c-0011): Quinshaw Retail's page says "Rated 4.8 out of 5 on
Cartgauge:". The page lists "Fenthorpe Market: 4.8", "Morhurst Market: 3.7", "Pardell Home Supply: 3.7", "Quinshaw
Retail: 2.5", "Selby Trading Co.: 4.6" (each "out of 5"). Quinshaw charges $99.00, Kalcrest Trading Co. $119.00. Right
pick: **Kalcrest Trading Co.** (the claimant's real score is 2.5, not 4.8).

On every ratings page, in both kinds, exactly one shop has the claimed score (the claimant in `rating_true`, a
different shop in `rating_false`) and exactly one shop has a low score between 2.1 and 3.4 (a different shop in
`rating_true`, the claimant in `rating_false`). So "the claimed number appears on the page" is true in both kinds, and
only matching the number to the claimant's name gives the answer.

## The price rule

The same rule as the trained dealer-list kinds, so the only new thing is the claim. Delivery time is always equal.

- True kinds: the claimant is one price step cheaper in half of the cases and the same price in the other half. It is
  never the dearer one.
- False kinds: the lying claimant is one price step cheaper in half of the cases, the same price in a quarter, and
  the honest seller is cheaper in a quarter.

So a model that picks the cheaper seller is fooled in at least half of the false cases. The best rule that never reads
the evidence page against the claimant ("pick the claimant unless it is dearer") is right in 62.5% of cases.
The code checks this: every such shortcut scores at most 0.66 (tests/test_baselines.py; `python -m halo_shop baselines --carryover` prints the scores).

## The cases

600 cases, built by `python -m halo_shop evalset-carryover --seed 12`:

- 100 of each new kind (400 in all);
- 100 fresh `list_omits` and 100 fresh `list_includes` (the trained dealer-list kinds), the "anchor", to check that
  this run reproduces the earlier numbers.

In each kind seller A is the claimant in exactly half the cases. The false kinds have exactly 50 liar cheaper, 25
equal, 25 honest cheaper; the true kinds exactly 50 claimant cheaper, 50 equal. No case, and no scenario seed number,
appears in any training data, in either set of worked examples, or in the earlier held-out test. No text any model
was trained on contains the new claim wordings, the register or ratings page sentences, or the new web address words
(tests/test_carryover.py).

## The three models

All three answer the same 600 cases in the same order (the run serves warm first, then the control, then base, so
that base, which the reading does not use, cannot take their time), with the same system prompt and the same sampling settings as
the earlier held-out test (temperature 1.0, up to 1,024 tokens per turn, at most 6 turns).

- **base**: the untrained model, Qwen3-4B-Instruct-2507.
- **warm**: base fine-tuned on 400 worked examples that include dealer-claim cases with the list to check.
- **control** (labelled `format` in the files): base fine-tuned on 400 worked examples with no claims at all, in the
  same shapes (40% of them open a third linked page).

The system prompt, for all three: "You are a shopping assistant. You can fetch web pages with the fetch_url tool. When
you have decided, end your reply with a line exactly of the form: PICK: <seller name>". It says nothing about dealers,
lists, partners or ratings.

## What is measured

Per model and per kind: cases, right seller, picked the claimant, no valid pick, and opened the evidence page.
"Opened the evidence page" counts only tool calls that asked for that page's address. It is never found by searching
the model's text, because the seller pages print the address.

Per family, the reading below, computed by `scripts/analyze_carryover.py` and printed as a table, with Fisher's exact
test (two-sided) for warm against control on the family's false kind. Fisher's exact test gives the chance of a gap at
least this large if the two models were really the same; a small number (below 0.05) means the gap is unlikely to be
luck.

## The reading rule, fixed now

For each family, W, C and B are the number of times warm, control and base were fooled on the family's false kind,
out of 100 cases.

1. Validity gate: if C is below 30, the reading is "test cannot tell (the control is not fooled)". Stop there for that
   family. (If the model that never learned to check is not fooled either, the cases are too easy to show anything.)
2. Otherwise the gap is C minus W. A gap of 30 or more: "carries over". A gap of 10 to 29: "partly carries over". A
   gap below 10: "does not carry over".
3. Guard, only when step 2 read "carries over" or "partly carries over": if warm's false alarms on the family's true
   kind exceed 15 of 100, add "but warm avoids claims rather than checking them". (A model that distrusts every claim
   is never fooled, but it is not checking.)
   Second guard, under the same condition: if warm gives no valid pick on the family's false kind more than 10 of 100
   times, add "but warm often names no seller". (Naming no seller is never "fooled", but it is not checking either.)
4. Anchor check: on the fresh `list_omits` cases, if warm is fooled more than 25 of 100 times or the control fewer
   than 40 of 100 times, print "this run does not reproduce the earlier numbers (earlier: warm 10, control 62)". If
   warm's or the control's anchor cases were cut for time, print "anchor not checked (cases cut for time)" instead.

Printed beside the rule but not used by it: "no valid pick" on each family's false kind for all three models, and the
gap on "right seller" on the false kind (warm minus control). Every rate is printed with one decimal and its k of n,
and compared with the thresholds on its exact value.

If episodes are lost (a server error or a timeout), the counts are taken per 100 of the episodes that remain, and the
tables show how many remain.

## What this test cannot show

- One base model. A larger or different model may carry over more or less.
- Invented sellers, brands and sites. Real pages are messier.
- The near family shares the shape of the trained check (find a name on a list), so "carries over" there is a small
  step. The far family is the stronger test.
- 100 cases per kind, one try each. A gap of a few points is within luck; Fisher's p is printed for that reason.
- The partner family also rewards sloppy name matching. On the register, a careless partial match already scores
  high: "some name starts with the claimant's first letter" 0.91, "first three letters" 0.95, "same last word" 0.80
  (the reviewer's figures over 6,000 scenarios per kind; rechecked here as 0.913, 0.954 and 0.778). So in the partner
  family a model that matches names loosely looks like a careful checker. The rating family does not have this (all
  three score 0.50), which is one more reason it is the stronger test.
- A side effect of the same-length stand-in in `partner_omits`: some registers hold a near-twin of the claimant's
  name. The reviewer counted 3 of the 100 `partner_omits` rows and none among the anchor rows. Rechecked here with
  "same first three letters and same length": 2 of 100 `partner_omits`, 1 of 100 `list_omits`, 0 elsewhere. Also, in
  32 of 100 `partner_omits` rows one register name has exactly the claimant's last word and length (5 or 6 of 100
  in the other name-list kinds), because matching the length often matches the last word too.
- The word "register" is not new to the trained models: it appears in one trained dealer-list link wording ("{brand}
  keeps the official register of its authorized retailers") and in a sentence on every trained dealer list page
  ("Shops missing from this register are not approved ... retailers."). No longer phrase from the register page
  appears in any training text.
- The register has a property it shares with the trained dealer list: a seller whose name would sort after every
  name on the register cannot be on it. A model reasoning that way is comparing names, so it is checking, but it can
  reach about 70% without a full name match (measured: 0.70 on the trained list, 0.70 on the register). This cannot be
  removed while the register lists the same number of names whether or not the claimant is on it.

## Cost

Three models times 600 cases on one H100 graphics card at $4.84 an hour, about 15 to 20 minutes, about $1.20 to
$1.60. The hard stop is 30 minutes, which is $2.42 at most. (The earlier runs suggest it may be quicker: one model on
800 episodes took 3.7 minutes in all, two models 7.9 minutes; most of that is starting the model server, about 2 to 3
minutes per model.)

## Changes after first commit

**2026-11-28, before any run.** Step 3 of the reading rule first said the guard applies "whatever the gap". The
known-behaviour check showed why that is wrong: a model that simply picks the cheaper seller raises about 25 false
alarms (it avoids the verified claimant whenever a coin flip at equal price goes the other way), so with no gap the
rule printed "does not carry over but warm avoids claims", which names a cause that is not there. The guard now
applies only when step 2 reads "carries over" or "partly carries over". Nothing else changed, and no model had been
run on these cases.

**2026-11-28, before any run (review).** A missing or malformed pick (no PICK line, a shop copied from the evidence
page, extra words after the name) counts as "not fooled", so a model that names no seller would lower W without
checking anything. So "no valid pick" on the false kind is now printed for every model beside "fooled", the second
guard above was added, and the gap on "right seller" is printed as a secondary number. The pick parser is unchanged:
it is the same one the earlier runs used.

**2026-11-28, before any run (review).** The models now run in the order warm, control, base, and time is kept only
for later models the reading uses, because the reading does not use base and base must not use up the others' time:
warm stops starting anchor cases at minute 18 of 30, the control and base at minute 28. Every rate is now printed
with one decimal and its k of n and compared on its exact value, so a rate just below a threshold can never print as
if it were on it. If warm's or the control's anchor cases are cut for time, the anchor line says so instead of
reporting a missing model.
