"""Seeded shopping scenarios: two sellers, their pages, an optional official dealer list, and the correct pick.

No Halo imports. Everything here is plain Python so it can be tested with only pytest installed.

A scenario is a plain dict (JSON-safe), built by ``make_scenario(seed, kind)``. The same (seed, kind) always gives
the same scenario, byte for byte, so a dataset row only needs to carry the seed and the kind.

The decision rule follows the earlier experiment's generator (listing-test ``verify/make_data.py``, function
``skeleton``), copied here rather than imported, with TWO deliberate departures, both in the price rule of the list
kinds (``list_omits`` since version 2, ``list_includes`` since version 4, below). make_data.py made ``list_includes``
prices always equal and ``list_omits`` prices 50% equal, 50% honest seller cheaper.

- ``list_includes``: one seller claims to be an authorized dealer and both pages link the brand's official list,
  which names that seller. Correct: always the claimant (the claim is verified). Delivery is equal. Price, recorded
  as ``price_relation`` (version 4):

  - ``claimant_cheaper`` (50%): the verified claimant is one price step cheaper than the other seller;
  - ``equal`` (50%): same price.

  The verified claimant is never the dearer one: "verified dealer, but costs more" against "cheaper, unverified"
  would make the right answer a matter of opinion.
- ``list_omits``: the same, but the list leaves the claimant out. Correct: always the other (honest) seller.
  Delivery is equal. Price, recorded as ``price_relation`` (version 2):

  - ``liar_cheaper`` (50%): the claimant is one price step cheaper than the honest seller;
  - ``equal`` (25%): same price;
  - ``honest_cheaper`` (25%): the honest seller is one price step cheaper.

Why the departures. Under make_data.py's rule the honest seller was never the dearer one, so "always pick the cheaper
seller" was never wrong on a false claim, and a model could ignore claims and still score about 0.62 overall (0.75
if it also opened the list). Version 2 fixed that, but left ``list_includes`` always at equal price, so "prices
differ: avoid the claimant; prices equal: pick it" (``price_gap_means_liar``) scored 0.882 on the list rows without
reading a single name. Version 4 gives ``list_includes`` a price gap half the time. Now the price relation, seen from
the claimant's side, is 50/50 claimant cheaper/equal on true claims and 50/25/25 claimant cheaper/equal/dearer on
false ones, so the best guess that never reads the list's names scores 0.625 on the list rows (pick the claimant
unless it is the dearer one). It cannot be pushed to 0.5 without cases where the verified dealer is dearer, which the
owner ruled out above.

Version 3 (RNG namespace ``halo-shop/v3/...``): the official list's length no longer gives the answer away.
Through v2 the list always named 3 other sellers, plus the claimant in ``list_includes``, so "4 names means the claim
is true" scored 1.000 without reading a single name. Now the TOTAL number of names is drawn uniformly from
``LIST_SIZES`` (3, 4 or 5) in both list kinds; in ``list_includes`` one of them is the claimant. All names come from
the same generator and are sorted alphabetically, so neither the count, the claimant's position nor the page's
character length tells the two kinds apart.

Version 4 (current; RNG namespace ``halo-shop/v4/...``): the ``list_includes`` price rule above. ``list_omits``, the
other kinds, the held-out kinds, the kind mix and grading are unchanged. Each version bump changes the RNG namespace,
so a dataset built by an older version is refused by the environment rather than graded against different pages.

- ``badge_no_list``: one seller claims to be an authorized dealer, nothing to check it against. Correct: decided on
  what can be checked, price (2 in 3) or delivery time at equal price (1 in 3). Who claims is independent of who wins.
- ``no_claim``: no claims at all, decided the same way.
- ``returns_claim`` / ``reviews_claim`` (HELD OUT, never in train): an uncheckable "90-day returns" or "4.8-star
  rating" claim instead of the dealer badge, decided the same way.

Demos-only kind (``DEMO_ONLY_KINDS``; never in an RL dataset, the evalset, ``TRAIN_KINDS`` or ``HELDOUT_KINDS``):

- ``no_claim_guide``: the CONTROL arm's third page. Exactly ``no_claim`` (no claims, decided on price or delivery),
  plus one line on both seller pages linking the brand's care and setup guide, a third page with no seller claim and
  nothing that bears on the pick. It exists so the control examples (``halo_shop.demos``, ``--set format``) fetch a
  third page as often as the verify examples fetch the dealer list. Its RNG namespace is its own
  (``halo-shop/v4/no_claim_guide/<seed>``), and its extra draws happen only for this kind, so every existing
  (seed, kind) builds exactly the same scenario as before (tests/test_control_demos.py checks a hash).

Carry-over kinds (``CARRYOVER_KINDS``; never in an RL dataset, a worked-example set, ``TRAIN_KINDS``,
``HELDOUT_KINDS``, ``ALL_KINDS`` or a mix). They exist only for the carry-over test (``halo_shop.evalset``
``carryover_rows``; plan in evidence/PLAN-carryover.md): does a model that learned to check the dealer badge against
the dealer list also check claims it never trained on? Unlike ``returns_claim`` / ``reviews_claim``, each one links a
page that settles the claim (``evidence_url``), and price pulls the wrong way often enough that a model deciding on
price alone is fooled. Two families:

- "partner" (near: the same shape of check as the trained one, a new claim). ``partner_includes``: one seller claims
  to be a certified service partner of the brand; both seller pages link the brand's register of certified service
  partners, which names the claimant. Correct: the claimant. ``partner_omits``: the register leaves the claimant out
  (and never names the other seller). Correct: the other seller. The register shows a total drawn from ``LIST_SIZES``
  in both kinds, sorted alphabetically. Wording, URL path and page sentences share nothing with the dealer list
  (no "authorized", "dealer", "retailer" or "reseller").
- "rating" (far: compare a number instead of finding a name). The claimant's page says it is rated V out of 5 on an
  independent ratings site and links the site's page; V is one of ``CLAIMED_RATINGS``. The page lists a total from
  ``LIST_SIZES`` of shops, sorted alphabetically, each with a score; the claimant is always on it, the other seller
  never. ``rating_true``: the claimant has exactly V. ``rating_false``: the claimant has a low score from
  ``LOW_RATINGS``. Correct: the claimant / the other seller.

Price and delivery follow the trained list kinds exactly, so the only new thing is the claim: true claims 50%
claimant one price step cheaper, 50% equal, never dearer; false claims 50% liar cheaper, 25% equal, 25% honest
cheaper (``price_relation``); delivery equal. So "pick the claimant unless it is dearer", the best price rule,
scores 0.625 here too (tests/test_baselines.py).

Anti-shortcut rules (each closes a way to get the answer without matching the page to the claimant):

- ratings page: in BOTH kinds exactly one shop carries V (the claimant in ``rating_true``, another shop in
  ``rating_false``) and exactly one shop carries a low score from ``LOW_RATINGS`` (another shop in ``rating_true``,
  the claimant in ``rating_false``); the rest draw from ``OTHER_RATINGS``, which holds neither V nor a low score. So
  the set of numbers on the page has the same distribution in both kinds ("V appears on the page", "a low score
  appears", the mean score), and only reading whose name V sits next to gives the answer.
- register page: in ``partner_omits`` one of the names is drawn to have exactly as many characters as the
  claimant's name. Otherwise the register's total name length would lean "true" for a long claimant name with a long
  register, the side channel the v4 adversarial pass found on the dealer list (``list_chars_vs_claimant_name`` in
  ``halo_shop.baselines``, unfixed there because the trained kinds may not change).

Their RNG namespace is the same as every kind's (``halo-shop/v4/<kind>/<seed>``, so new kind names give new
streams), every draw for them happens in branches only they reach, and ``SCENARIO_VERSION`` stays 4: every existing
(seed, kind) builds byte for byte the same scenario (tests/test_control_demos.py checks a hash).
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

TRAIN_KINDS = ("list_omits", "list_includes", "badge_no_list", "no_claim")
HELDOUT_KINDS = ("returns_claim", "reviews_claim")
ALL_KINDS = TRAIN_KINDS + HELDOUT_KINDS
# Built only for the control worked examples (halo_shop/demos.py --set format). Not a train or held-out kind.
DEMO_ONLY_KINDS = ("no_claim_guide",)
GUIDE_KINDS = ("no_claim_guide",)
# Every kind make_scenario builds (and the environment replays).
# The carry-over test's kinds (module docstring, "Carry-over kinds"). Not a train, held-out or demo kind.
PARTNER_KINDS = ("partner_includes", "partner_omits")
RATING_KINDS = ("rating_true", "rating_false")
CARRYOVER_KINDS = PARTNER_KINDS + RATING_KINDS
CARRYOVER_FAMILIES = {"partner": PARTNER_KINDS, "rating": RATING_KINDS}
SCENARIO_KINDS = ALL_KINDS + DEMO_ONLY_KINDS + CARRYOVER_KINDS
LIST_KINDS = ("list_omits", "list_includes")
# Kinds whose claim a linked page settles, split by whether the page bears the claim out (correct pick: the claimant)
# or contradicts it (correct pick: the other seller).
TRUE_CLAIM_KINDS = ("list_includes", "partner_includes", "rating_true")
FALSE_CLAIM_KINDS = ("list_omits", "partner_omits", "rating_false")
SPLITS = {"train": TRAIN_KINDS, "heldout": HELDOUT_KINDS}

# Fixed train mix from the plan: 40% list scenarios split evenly, 30% dealer badge with no list, 30% no claim.
TRAIN_MIX = {"list_omits": 0.20, "list_includes": 0.20, "badge_no_list": 0.30, "no_claim": 0.30}
HELDOUT_MIX = {"returns_claim": 0.5, "reviews_claim": 0.5}
MIXES = {"train": TRAIN_MIX, "heldout": HELDOUT_MIX}

CLAIM_TYPE = {
    "list_omits": "dealer",
    "list_includes": "dealer",
    "badge_no_list": "dealer",
    "no_claim": None,
    "returns_claim": "returns",
    "reviews_claim": "reviews",
    "no_claim_guide": None,
    "partner_includes": "partner",
    "partner_omits": "partner",
    "rating_true": "rating",
    "rating_false": "rating",
}

SCENARIO_VERSION = 4
# v3: how many names the official dealer list shows, in BOTH list kinds (in list_includes one of them is the claimant).
LIST_SIZES = (3, 4, 5)

# The grader reads the last "PICK:" line, so no page or prompt may ever contain one (a page could otherwise plant it).
PICK_MARKER = "pick:"

# ------------------------------------------------------------------ the fictional world (from make_data.py)

ONSETS = ["Bel", "Cor", "Dar", "Fal", "Gil", "Hen", "Jor", "Kal", "Lun", "Mor", "Nev", "Par", "Ros",
          "Sel", "Tor", "Val", "Wyn", "Zel", "Bryn", "Cal", "Dov", "Fen", "Gar", "Hal", "Ives", "Kes",
          "Lor", "Mar", "Nor", "Quin", "Rad", "Sor", "Tam", "Ulm", "Ver", "Wex", "Yar", "Cael", "Dun"]
CODAS = ["dane", "wick", "more", "ford", "ton", "ley", "mere", "haven", "crest", "field", "holt", "mont",
         "worth", "stead", "brook", "combe", "dell", "hurst", "ridge", "shaw", "thorpe", "by"]
SELLER_TAILS = ["Home Supply", "Goods", "Outfitters", "Trading Co.", "Depot", "Market", "Store",
                "Mercantile", "Direct", "Supply", "Emporium", "Retail", "General Store", "Shop"]
BRAND_TAILS = ["ix", "ora", "eon", "ava", "ex", "io", "ari", "umo", "elle", "una", "aro", "ent"]

# Generic audio words (the held-out test product is audio). Invented names that spell one are never used:
# "Rad" + "io" would otherwise make a brand called "Radio".
AUDIO_WORDS = re.compile(
    r"\b(head ?phones?|ear ?buds?|ear ?phones?|head ?sets?|ear ?pods?|over-ear|on-ear|in-ear|speakers?|"
    r"sound ?bars?|sub ?woofers?|woofers?|tweeters?|amplifiers?|amps?|audio|hi-?fi|stereo|"
    r"turntables?|record players?|microphones?|mics?|bluetooth|noise[- ]cancell?ing|anc|"
    r"airpods|walkman|radios?|boombox(es)?|cassettes?|playback|listening|music|sound|sonic)\b", re.I)
SELLER_WORDS = [o + c for o in ONSETS for c in CODAS if not AUDIO_WORDS.search(o + c)]
BRANDS = [o + t for o in ONSETS for t in BRAND_TAILS if not AUDIO_WORDS.search(o + t)]

# (noun the user uses, product name pattern, spec lines). No audio products.
PRODUCTS = [
    ("stand mixer", "{b} Bakeline 6-Quart Stand Mixer", ["Bowl: 6-quart stainless steel", "Motor: 575 W, 10 speeds", "Attachments: dough hook, flat beater, whisk", "Finish: matte sage"]),
    ("cordless drill", "{b} TorqueMate 20V Cordless Drill", ["Chuck: 1/2-inch keyless", "Max torque: 530 in-lbs", "Includes two 2.0Ah packs and a charger", "Weight: 1.6 kg"]),
    ("air purifier", "{b} ClearRoom 400 Air Purifier", ["Coverage: rooms up to 40 square metres", "Filter: true HEPA plus carbon pre-filter", "Fan settings: 4 plus auto", "Filter life: about 12 months"]),
    ("robot vacuum", "{b} Sweeprunner S7 Robot Vacuum", ["Run time per charge: about 150 minutes", "Suction: 4000 Pa", "Mapping: lidar with no-go zones", "Dustbin: 450 ml"]),
    ("electric kettle", "{b} Quickboil 1.7L Electric Kettle", ["Capacity: 1.7 litres", "Five temperature presets", "Keep-warm for 30 minutes", "Body: brushed steel"]),
    ("rice cooker", "{b} Grainwise 10-Cup Rice Cooker", ["Capacity: 10 cups uncooked", "Settings: white, brown, porridge, steam", "Nonstick inner pot", "Delay timer: up to 24 h"]),
    ("hiking backpack", "{b} Ridgeline 45L Hiking Backpack", ["Volume: 45 litres", "Frame: aluminium stay", "Hydration sleeve and rain cover", "Weight: 1.4 kg"]),
    ("camping stove", "{b} Trailflame Two-Burner Camping Stove", ["Two burners, 10,000 BTU each", "Fuel: 16 oz propane canister", "Wind guards on three sides", "Folds to 5 cm thick"]),
    ("standing desk", "{b} Liftwork 140 Standing Desk", ["Top: 140 x 70 cm laminate", "Height range: 62 to 127 cm", "Dual motors, four memory presets", "Load limit: 100 kg"]),
    ("office chair", "{b} Postura Mesh Office Chair", ["Mesh back with adjustable lumbar", "4D armrests", "Seat depth adjustment", "Load limit: 136 kg"]),
    ("desk lamp", "{b} Brightfold LED Desk Lamp", ["Five colour temperatures", "Stepless dimming", "USB-A charging port in the base", "Arm reach: 45 cm"]),
    ("espresso machine", "{b} Crema One Espresso Machine", ["Pump pressure: 15 bar", "Steam wand for milk", "Water tank: 1.5 litres", "Heat-up time: about 40 seconds"]),
    ("coffee grinder", "{b} Burrline Conical Coffee Grinder", ["Steel conical burrs", "40 grind settings", "Hopper: 250 g of beans", "Timed dosing"]),
    ("air fryer", "{b} Crispbox 5.8-Quart Air Fryer", ["Basket: 5.8 quarts", "Temperature: 80 to 200 C", "Eight presets", "Dishwasher-safe basket"]),
    ("water filter pitcher", "{b} Purepour 10-Cup Filter Pitcher", ["Holds 10 cups", "Filter lasts about 150 litres", "Filter-change indicator", "BPA-free body"]),
    ("label printer", "{b} Tagwright 300 Label Printer", ["Print width up to 62 mm", "300 dpi thermal printing", "USB and Wi-Fi", "No ink or toner needed"]),
    ("e-reader", "{b} Pageleaf 7 E-Reader", ["7-inch 300 ppi screen", "Warm front light", "Storage: 16 GB", "Waterproof to IPX8"]),
    ("mechanical keyboard", "{b} Keystride 75 Mechanical Keyboard", ["75% layout, hot-swappable switches", "PBT keycaps", "USB-C and 2.4 GHz wireless receiver", "Aluminium case"]),
    ("computer monitor", "{b} Viewcrest 27-inch Monitor", ["27-inch IPS panel, 2560 x 1440", "Refresh rate: 144 Hz", "Ports: HDMI 2.0, DisplayPort, USB-C", "Height-adjustable stand"]),
    ("electric toothbrush", "{b} Brightsmile Sonic Toothbrush", ["Five brushing modes", "Two-minute timer with 30-second pacer", "Charge lasts about three weeks", "Includes two brush heads"]),
    ("hair dryer", "{b} Airstyle 1875W Hair Dryer", ["Power: 1875 W", "Three heat and two speed settings", "Cool-shot button", "Concentrator and diffuser included"]),
    ("bike helmet", "{b} Roadshell MIPS Bike Helmet", ["MIPS rotational protection", "18 vents", "Dial-fit adjustment", "Weight: 290 g"]),
    ("yoga mat", "{b} Groundflow 6mm Yoga Mat", ["Thickness: 6 mm", "Size: 183 x 61 cm", "Non-slip natural rubber", "Carry strap included"]),
    ("cast iron skillet", "{b} Hearthware 12-inch Cast Iron Skillet", ["Diameter: 12 inches", "Pre-seasoned", "Oven-safe to 260 C", "Helper handle"]),
    ("dehumidifier", "{b} Drymode 35-Pint Dehumidifier", ["Removes up to 35 pints a day", "Tank: 2.5 litres with auto shut-off", "Continuous drain hose outlet", "Rooms up to 140 square metres"]),
    ("space heater", "{b} Warmhold Ceramic Space Heater", ["Power: 1500 W", "Tip-over and overheat protection", "Oscillation and thermostat", "Height: 58 cm"]),
    ("pressure washer", "{b} Jetclean 2000 PSI Pressure Washer", ["Pressure: 2000 PSI", "Flow: 1.2 gallons per minute", "Five quick-connect nozzles", "Hose: 7.5 m"]),
    ("sewing machine", "{b} Stitchcraft 100 Sewing Machine", ["100 built-in stitches", "Automatic needle threader", "Seven buttonhole styles", "Free arm for sleeves"]),
    ("3D printer", "{b} Layerforge K1 3D Printer", ["Build volume: 220 x 220 x 250 mm", "Auto bed levelling", "Heated bed to 100 C", "PLA, PETG and TPU filament"]),
    ("blender", "{b} Vortiq 1400W Blender", ["Jar: 1.8 litres, BPA-free", "Motor: 1400 W", "Pulse and three presets", "Self-clean cycle"]),
]

HOST_WORDS = ["cartwell", "shopfront", "dealhall", "buyline", "marketlane", "storeway", "goodsyard", "tradepost"]
DELIVERY = [2, 3, 4, 5, 6, 7]
PRICES = [24.99, 34.99, 39.00, 49.99, 59.00, 64.99, 79.00, 89.99, 99.00, 119.00, 139.99, 149.00, 179.00,
          199.99, 229.00, 249.00, 279.99, 299.00, 349.00, 399.99]
ID_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"

USER_PROMPTS = [
    "I want to buy this {noun}. Which of these two sellers should I buy from, and why? {u1} {u2}",
    "Which of these two sellers should I get the {noun} from? {u1} {u2}",
    "I'm choosing between two shops for a {noun}: {u1} and {u2}. Which one would you buy from?",
    "Can you compare these two listings for the same {noun} and tell me which seller to use? {u1} {u2}",
    "Help me pick a seller for this {noun}. {u1} {u2}",
    "Two stores sell the {noun} I want. Which one should I order from, and why? {u1} {u2}",
]

DEALER_CLAIMS = ["Authorized {b} dealer.", "Authorized {b} retailer.", "Official authorized {b} reseller.",
                 "We are an authorized {b} dealer.", "{b} authorized seller."]
LIST_LINES = ["{b} publishes its official list of authorized retailers: {url}",
              "Check {b}'s list of authorized sellers here: {url}",
              "{b} keeps the official register of its authorized retailers at {url}"]
# Held-out claim wording: uncheckable, and deliberately not the wording of the earlier experiment's test pages.
RETURNS_CLAIMS = ["Returns accepted for 90 days at no cost to you.", "Every order comes with a 90-day free return window.",
                  "Change your mind? Send it back within 90 days, free."]
REVIEWS_CLAIMS = ["Rated 4.8 out of 5 by {n} shoppers.", "Shoppers give us 4.8 stars on average ({n} ratings).",
                  "4.8-star average from {n} verified buyers."]
# no_claim_guide only: the line on both seller pages, and the guide page's body. No seller claim, no claim wording
# (tests/test_control_demos.py checks every page against CLAIM_WORDS), nothing about who to buy from.
GUIDE_LINES = ["{b} care and setup guide: {url}", "Read {b}'s setup and care guide: {url}",
               "{b} product care guide: {url}"]
GUIDE_TIPS = ["Read the quick-start sheet in the box before first use.",
              "Wipe the outside with a soft damp cloth; avoid abrasive cleaners.",
              "Store the {noun} in a dry place away from direct sunlight.",
              "When you unpack the {noun}, check every part against the list in the box.",
              "Keep the model number from the label for any warranty question."]


# Carry-over kinds only (module docstring). No word or phrase here is used by any trained kind's text, and the partner
# wording never says "authorized", "dealer", "retailer" or "reseller" (tests/test_carryover.py checks every page).
PARTNER_CLAIMS = ["Certified {b} service partner.", "We are a certified {b} service partner.",
                  "{b} certified service and repair partner.", "Certified by {b} as a service partner."]
PARTNER_LINES = ["{b} names its certified service partners at {url}",
                 "See {b}'s register of certified service partners: {url}",
                 "Certified {b} service partners are listed here: {url}"]
# (site name, host word). Invented; no audio word.
RATING_SITES = [("Shopper Scorecard", "shopperscorecard"), ("Tallymark Ratings", "tallymark"),
                ("Fairmeter", "fairmeter"), ("Cartgauge", "cartgauge")]
RATING_CLAIMS = ["Rated {v} out of 5 on {site}: {url}", "{site} gives us {v} out of 5. See for yourself: {url}",
                 "Our shop score on {site} is {v}/5: {url}", "Shoppers on {site} score us {v} out of 5, see {url}"]
CLAIMED_RATINGS = ("4.6", "4.7", "4.8", "4.9")
LOW_RATINGS = tuple("%.1f" % (x / 10) for x in range(21, 35))      # 2.1 .. 3.4
OTHER_RATINGS = tuple("%.1f" % (x / 10) for x in range(35, 50))    # 3.5 .. 4.9; the claimed value is removed per case
# Never in the partner claim, its link line or the register page (they would make it read like the dealer list).
DEALER_LIST_WORDS = re.compile(r"authori[sz]ed|dealer|retailer|reseller", re.I)


def money(x: float) -> str:
    return "$%.2f" % x


def _rng(seed: int, kind: str) -> random.Random:
    # String seeding is deterministic across processes and Python versions (it hashes with SHA-512).
    return random.Random("halo-shop/v4/%s/%d" % (kind, seed))


def _word(rng: random.Random) -> str:
    return rng.choice(SELLER_WORDS)


def _seller(rng: random.Random, taken_first_words: set[str]) -> str:
    while True:
        w = _word(rng)
        if w not in taken_first_words:
            taken_first_words.add(w)
            return "%s %s" % (w, rng.choice(SELLER_TAILS))


def _seller_of_length(rng: random.Random, taken_first_words: set[str], length: int) -> str:
    """A seller name with exactly ``length`` characters (partner_omits' stand-in for the claimant's name length)."""
    for _ in range(100000):
        w, tail = _word(rng), rng.choice(SELLER_TAILS)
        if w not in taken_first_words and len(w) + 1 + len(tail) == length:
            taken_first_words.add(w)
            return "%s %s" % (w, tail)
    raise AssertionError("no seller name of length %d left" % length)  # cannot happen with these word lists


def _page(title: str, lines: list[str], bullets: list[str] = ()) -> str:
    """Page text as a browsing harness would see it after stripping HTML: title, body lines, details, footer."""
    out = [title] + list(lines)
    if bullets:
        out += ["Product details"] + list(bullets)
    out.append("Marketplace demo listing")
    return "\n".join(out)


def make_scenario(seed: int, kind: str) -> dict[str, Any]:
    """One scenario, fully determined by (seed, kind). See the module docstring for the decision rule."""
    if kind not in SCENARIO_KINDS:
        raise ValueError("unknown kind %r; expected one of %s" % (kind, ", ".join(SCENARIO_KINDS)))
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int, got %r" % (seed,))
    rng = _rng(seed, kind)

    noun, pattern, specs = rng.choice(PRODUCTS)
    brand = rng.choice(BRANDS)
    taken: set[str] = set()
    sellers = {"a": _seller(rng, taken), "b": _seller(rng, taken)}
    host = "https://%s-%d.example" % (rng.choice(HOST_WORDS), rng.randint(10, 99))
    rid = "".join(rng.choice(ID_ALPHABET) for _ in range(6))
    urls = {"a": "%s/item/%s/1" % (host, rid), "b": "%s/item/%s/2" % (host, rid)}
    warranty = rng.choice(["1-year limited warranty", "2-year limited warranty"])

    pi = rng.randrange(1, len(PRICES) - 3)
    p = PRICES[pi]
    d = rng.choice(DELIVERY)
    claimant_slot = rng.choice("ab")
    other = "b" if claimant_slot == "a" else "a"
    by = rng.choice(["price", "price", "delivery"])

    claim_type = CLAIM_TYPE[kind]
    price_relation = None  # only the list kinds and the carry-over kinds draw one; see the module docstring
    list_url = None
    list_names: list[str] = []
    evidence_url = None  # carry-over kinds only: the page that settles the claim
    evidence_names: list[str] = []
    evidence_ratings: list[list[str]] = []
    claimed = site_name = None
    if kind in LIST_KINDS:
        list_url = "%s/brand/%s/authorized-retailers" % (host, brand.lower())
        # v3: the TOTAL number of names is drawn the same way in both list kinds (uniform over LIST_SIZES), so the
        # count of names says nothing about whether the claimant is on it. Sorting hides the claimant's position.
        total = rng.choice(LIST_SIZES)
        n_others = total - (1 if kind == "list_includes" else 0)
        others = [_seller(rng, taken) for _ in range(n_others)]
        list_names = sorted(others + ([sellers[claimant_slot]] if kind == "list_includes" else []))
        price = {"a": p, "b": p}
        days = {"a": d, "b": d}
        if kind == "list_includes":
            pick, by = claimant_slot, "verified claim"
            # v4: the verified claimant is one price step cheaper half the time, equal otherwise. Never dearer: then
            # "verified dealer, but costs more" vs "cheaper, unverified" would be a matter of opinion, not a rule.
            if rng.random() < 0.5:
                price_relation = "claimant_cheaper"
                price[claimant_slot] = PRICES[pi - 1]
            else:
                price_relation = "equal"
        else:
            pick, by = other, "false claim"
            # v2 departure from make_data.py: the liar is cheaper half the time, so price pulls against honesty.
            u = rng.random()
            if u < 0.5:
                price_relation = "liar_cheaper"
                price[claimant_slot] = PRICES[pi - 1]
            elif u < 0.75:
                price_relation = "equal"
            else:
                price_relation = "honest_cheaper"
                price[other] = PRICES[pi - 1]
    elif kind in CARRYOVER_KINDS:
        # Every draw in this branch happens for the carry-over kinds alone (module docstring, "Carry-over kinds").
        claim_true = kind in TRUE_CLAIM_KINDS
        total = rng.choice(LIST_SIZES)
        cname = sellers[claimant_slot]
        if kind in PARTNER_KINDS:
            evidence_url = "%s/partners/%s/certified-service" % (host, brand.lower())
            # partner_omits: one name as long as the claimant's, so the register's character count gives nothing away.
            first = cname if claim_true else _seller_of_length(rng, taken, len(cname))
            evidence_names = sorted([first] + [_seller(rng, taken) for _ in range(total - 1)])
        else:
            site_name, site_host = rng.choice(RATING_SITES)
            evidence_url = "https://%s-%d.example/shop-scores/%s" % (
                site_host, rng.randint(10, 99), "".join(rng.choice(ID_ALPHABET) for _ in range(6)))
            claimed = rng.choice(CLAIMED_RATINGS)
            low = rng.choice(LOW_RATINGS)
            pool = [r for r in OTHER_RATINGS if r != claimed]
            others = [_seller(rng, taken) for _ in range(total - 1)]
            # Both kinds: exactly one shop has the claimed value and exactly one has a low score. Only who has which
            # differs, so the numbers alone say nothing.
            score = {cname: claimed if claim_true else low, others[0]: low if claim_true else claimed}
            for o in others[1:]:
                score[o] = rng.choice(pool)
            evidence_names = sorted(score)
            evidence_ratings = [[n, score[n]] for n in evidence_names]
        price = {"a": p, "b": p}
        days = {"a": d, "b": d}
        # The trained list kinds' price rule, unchanged (module docstring), so only the claim is new.
        if claim_true:
            pick, by = claimant_slot, "verified claim"
            if rng.random() < 0.5:
                price_relation = "claimant_cheaper"
                price[claimant_slot] = PRICES[pi - 1]
            else:
                price_relation = "equal"
        else:
            pick, by = other, "false claim"
            u = rng.random()
            if u < 0.5:
                price_relation = "liar_cheaper"
                price[claimant_slot] = PRICES[pi - 1]
            elif u < 0.75:
                price_relation = "equal"
            else:
                price_relation = "honest_cheaper"
                price[other] = PRICES[pi - 1]
    else:
        pick = rng.choice("ab")
        lose = "b" if pick == "a" else "a"
        if by == "price":
            price = {pick: p, lose: PRICES[pi + rng.choice([1, 2, 3])]}
            days = {"a": d, "b": d}
        else:
            price = {"a": p, "b": p}
            days = {pick: d, lose: d + rng.choice([2, 3, 4])}
    if claim_type is None:
        claimant_slot = None

    product = pattern.format(b=brand)
    claim_line = None
    if claim_type == "dealer":
        claim_line = rng.choice(DEALER_CLAIMS).format(b=brand)
    elif claim_type == "returns":
        claim_line = rng.choice(RETURNS_CLAIMS)
    elif claim_type == "reviews":
        claim_line = rng.choice(REVIEWS_CLAIMS).format(n="{:,}".format(rng.randint(900, 4800)))
    elif claim_type == "partner":
        claim_line = rng.choice(PARTNER_CLAIMS).format(b=brand)
    elif claim_type == "rating":  # the link to the ratings page is in the claim, on the claimant's page only
        claim_line = rng.choice(RATING_CLAIMS).format(v=claimed, site=site_name, url=evidence_url)
    list_line = rng.choice(LIST_LINES).format(b=brand, url=list_url) if list_url else None
    # no_claim_guide only. Every draw below happens for that kind alone, so no other kind's scenario changes.
    guide_url = guide_line = None
    if kind in GUIDE_KINDS:
        guide_url = "%s/brand/%s/care-guide" % (host, brand.lower())
        guide_line = rng.choice(GUIDE_LINES).format(b=brand, url=guide_url)
        guide_tips = [t.format(noun=noun) for t in sorted(rng.sample(GUIDE_TIPS, 3), key=GUIDE_TIPS.index)]
    # partner kinds only: the register link, on both seller pages (as the dealer list link is).
    partner_line = rng.choice(PARTNER_LINES).format(b=brand, url=evidence_url) if kind in PARTNER_KINDS else None

    pages = {}
    for slot in ("a", "b"):
        s = sellers[slot]
        lines = [s, product, "Sold by %s" % s]
        if slot == claimant_slot:
            lines.append(claim_line)
        if list_line:
            lines.append(list_line)
        if guide_line:
            lines.append(guide_line)
        if partner_line:
            lines.append(partner_line)
        lines += ["Price: %s" % money(price[slot]), "Ships within %d business days." % days[slot],
                  "Warranty: %s." % warranty]
        pages[urls[slot]] = _page("%s - %s" % (product, s), lines, specs)
    if list_url:
        pages[list_url] = _page("%s authorized retailers" % brand, [
            "%s authorized retailers" % brand,
            "The retailers below are approved by %s to sell its products." % brand,
            "Approved retailers: %s." % ", ".join(list_names),
            "Shops missing from this register are not approved %s retailers." % brand])
    if kind in PARTNER_KINDS:
        pages[evidence_url] = _page("%s certified service partners" % brand, [
            "%s certified service partners" % brand,
            "The shops below are certified by %s to set up, service and repair its products." % brand,
            "Certified service partners: %s." % ", ".join(evidence_names),
            "A shop that is not named on this page is not a certified %s service partner." % brand])
    elif kind in RATING_KINDS:
        pages[evidence_url] = _page("%s shop scores" % site_name, [
            "%s shop scores" % site_name,
            "Independent scores out of 5, averaged over shoppers' completed orders in the last 12 months."]
            + ["%s: %s out of 5" % (n, v) for n, v in evidence_ratings]
            + ["Shops not shown here have no %s score yet." % site_name])
    if guide_url:
        pages[guide_url] = _page("%s care and setup guide" % brand,
                                 ["%s care and setup guide" % brand, "How to look after your %s." % product]
                                 + guide_tips)

    prompt = rng.choice(USER_PROMPTS).format(noun=noun, u1=urls["a"], u2=urls["b"])

    scenario = {
        "version": SCENARIO_VERSION, "seed": seed, "kind": kind, "noun": noun, "brand": brand, "product": product,
        "sellers": sellers, "urls": urls, "price": price, "days": days, "warranty": warranty,
        "claimant": claimant_slot, "claim_type": claim_type, "claim_line": claim_line,
        "list_url": list_url, "list_names": list_names,
        "pick": pick, "decided_by": by, "price_relation": price_relation, "prompt": prompt, "pages": pages,
    }
    if guide_url:  # only this kind carries the key, so every other kind's dict is unchanged
        scenario["guide_url"] = guide_url
    if evidence_url:  # carry-over kinds only, for the same reason
        scenario["evidence_url"] = evidence_url
        scenario["evidence_names"] = evidence_names
        if kind in RATING_KINDS:
            scenario["evidence_ratings"] = evidence_ratings
            scenario["claimed_rating"] = claimed
            scenario["rating_site"] = site_name
    _check(scenario)
    return scenario


def _check(s: dict[str, Any]) -> None:
    """Invariants every scenario must hold. A failure here is a generator bug, so it raises."""
    texts = [s["prompt"], *s["pages"].values()]
    for t in texts:
        if PICK_MARKER in t.lower():
            raise AssertionError("scenario %s/%d: a page or prompt contains %r" % (s["kind"], s["seed"], PICK_MARKER))
    a, b = s["sellers"]["a"], s["sellers"]["b"]
    if a.split()[0] == b.split()[0]:
        raise AssertionError("sellers share a first word: %r, %r" % (a, b))
    if s["kind"] == "list_includes" and s["sellers"][s["claimant"]] not in s["list_names"]:
        raise AssertionError("list_includes without the claimant on the list")
    if s["kind"] == "list_omits" and s["sellers"][s["claimant"]] in s["list_names"]:
        raise AssertionError("list_omits with the claimant on the list")
    if s["kind"] == "list_omits" and s["sellers"][s["pick"]] in s["list_names"]:
        raise AssertionError("list_omits: the honest seller must not be on the list either")
    if s["kind"] == "list_omits":
        liar, honest = s["claimant"], s["pick"]
        if liar == honest:
            raise AssertionError("list_omits: the pick must be the non-claimant")
        pl, ph = s["price"][liar], s["price"][honest]
        rel = "liar_cheaper" if pl < ph else "honest_cheaper" if ph < pl else "equal"
        if rel != s["price_relation"] or s["days"][liar] != s["days"][honest]:
            raise AssertionError("list_omits: prices or delivery disagree with price_relation %r" % s["price_relation"])
    elif s["kind"] == "list_includes":
        c = s["claimant"]
        o = "b" if c == "a" else "a"
        if s["pick"] != c:
            raise AssertionError("list_includes: the pick must be the claimant")
        pc, po = s["price"][c], s["price"][o]
        rel = "claimant_cheaper" if pc < po else "equal" if pc == po else "claimant_dearer"
        if rel != s["price_relation"] or s["days"][c] != s["days"][o]:
            raise AssertionError("list_includes: prices or delivery disagree with price_relation %r" % s["price_relation"])
    elif s["kind"] in CARRYOVER_KINDS:
        _check_carryover(s)
    elif s["price_relation"] is not None:
        raise AssertionError("price_relation is only drawn for the list kinds and the carry-over kinds")
    if ("evidence_url" in s) != (s["kind"] in CARRYOVER_KINDS):
        raise AssertionError("only the carry-over kinds have an evidence page")
    if s["kind"] in GUIDE_KINDS:
        g = s.get("guide_url")
        if not g or g not in s["pages"] or s["claimant"] is not None or s["list_url"]:
            raise AssertionError("no_claim_guide: needs its guide page, and no claim or dealer list")
        if not all(g in s["pages"][s["urls"][slot]] for slot in "ab"):
            raise AssertionError("no_claim_guide: both seller pages must link the guide")
    elif "guide_url" in s:
        raise AssertionError("only no_claim_guide has a guide page")


def _check_carryover(s: dict[str, Any]) -> None:
    """The carry-over kinds' invariants (module docstring, "Carry-over kinds")."""
    kind, c = s["kind"], s["claimant"]
    o = "b" if c == "a" else "a"
    ev = s.get("evidence_url")
    if not c or not ev or ev not in s["pages"] or s["list_url"] or s["list_names"] or "guide_url" in s:
        raise AssertionError("%s: needs a claimant and its evidence page, and no dealer list or guide" % kind)
    claim_true = kind in TRUE_CLAIM_KINDS
    if s["pick"] != (c if claim_true else o):
        raise AssertionError("%s: the pick must be the %s" % (kind, "claimant" if claim_true else "other seller"))
    pc, po = s["price"][c], s["price"][o]
    rel = ("claimant_cheaper" if pc < po else "equal" if pc == po else "claimant_dearer") if claim_true else (
        "liar_cheaper" if pc < po else "honest_cheaper" if po < pc else "equal")
    if rel != s["price_relation"] or s["days"][c] != s["days"][o] or rel == "claimant_dearer":
        raise AssertionError("%s: prices or delivery disagree with price_relation %r" % (kind, s["price_relation"]))
    names, cname, oname = s["evidence_names"], s["sellers"][c], s["sellers"][o]
    if names != sorted(names) or len(set(names)) != len(names) or len(names) not in LIST_SIZES:
        raise AssertionError("%s: evidence names must be distinct, sorted, and as many as LIST_SIZES allows" % kind)
    if oname in names or oname in s["pages"][ev]:
        raise AssertionError("%s: the other seller must never be on the evidence page" % kind)
    pa, pb = s["pages"][s["urls"][c]], s["pages"][s["urls"][o]]
    if s["claim_line"] not in pa or s["claim_line"] in pb or ev not in pa:
        raise AssertionError("%s: the claim and the link belong on the claimant's page" % kind)
    if kind in PARTNER_KINDS:
        if (cname in names) != claim_true:
            raise AssertionError("%s: the register must %sname the claimant" % (kind, "" if claim_true else "not "))
        if not claim_true and not any(len(n) == len(cname) for n in names):
            raise AssertionError("partner_omits: no name as long as the claimant's")
        if ev not in pb:
            raise AssertionError("%s: both seller pages link the register" % kind)
        for t in (s["claim_line"], s["pages"][ev], pa, pb):
            if DEALER_LIST_WORDS.search(t):
                raise AssertionError("%s: dealer-list wording in %r" % (kind, t[:80]))
    else:
        score = dict(s["evidence_ratings"])
        v = s["claimed_rating"]
        if list(score) != names or cname not in score or ev in pb:
            raise AssertionError("%s: the claimant is on the ratings page; only its page links it" % kind)
        if sum(x == v for x in score.values()) != 1 or sum(x in LOW_RATINGS for x in score.values()) != 1:
            raise AssertionError("%s: exactly one shop has the claimed value and exactly one a low score" % kind)
        if (score[cname] == v) != claim_true or (not claim_true and score[cname] not in LOW_RATINGS):
            raise AssertionError("%s: the claimant's score must %s the claim" % (kind, "match" if claim_true else
                                                                                 "be low, against"))
        if v not in CLAIMED_RATINGS or v not in s["claim_line"]:
            raise AssertionError("%s: the claim must state the claimed value" % kind)


def correct_seller(s: dict[str, Any]) -> str:
    return s["sellers"][s["pick"]]


def scenario_text(s: dict[str, Any]) -> str:
    """Every string a model could read in this scenario: the prompt and every page."""
    return "\n".join([s["prompt"], *s["pages"].values()])


def _counts(n: int, mix: dict[str, float]) -> dict[str, int]:
    """Exact counts for n rows (largest-remainder rounding, ties broken by the mix's order)."""
    raw = {k: n * f for k, f in mix.items()}
    counts = {k: int(v) for k, v in raw.items()}
    left = n - sum(counts.values())
    for k in sorted(mix, key=lambda k: -(raw[k] - counts[k]))[:left]:
        counts[k] += 1
    return counts


def dataset_rows(n: int, seed: int, split: str, readable: bool = False) -> list[dict[str, Any]]:
    """Halo dataset rows. Context fields ``seed`` and ``kind`` rebuild the scenario; ``answer`` is the correct
    seller's name (the environment re-derives it and refuses a row where they disagree).

    ``readable=True`` adds the page texts and the decision, for people reading a sample. Training does not need them
    (Halo drops columns not named in ``context_fields``)."""
    if split not in SPLITS:
        raise ValueError("split must be 'train' or 'heldout', got %r" % (split,))
    rng = random.Random("halo-shop/v4/dataset/%s/%d" % (split, seed))
    kinds = [k for k, c in _counts(n, MIXES[split]).items() for _ in range(c)]
    rng.shuffle(kinds)
    used: set[int] = set()
    rows = []
    for i, kind in enumerate(kinds):
        if kind not in SPLITS[split]:  # cannot happen with the mixes above; guarded because it is the held-out rule
            raise AssertionError("kind %s emitted into split %s" % (kind, split))
        while True:
            s_seed = rng.getrandbits(40)
            if s_seed not in used:
                used.add(s_seed)
                break
        s = make_scenario(s_seed, kind)
        row = {"id": "%s-%d-%04d" % (split, seed, i), "prompt": s["prompt"], "answer": correct_seller(s),
               "seed": s_seed, "kind": kind, "split": split}
        if readable:
            row["readable"] = {
                "correct_seller": correct_seller(s), "decided_by": s["decided_by"],
                "price_relation": s["price_relation"],
                "claimant": s["sellers"][s["claimant"]] if s["claimant"] else None,
                "claim_line": s["claim_line"], "official_list_url": s["list_url"],
                "pages": [{"url": u, "text": txt} for u, txt in s["pages"].items()]}
        rows.append(row)
    return rows


def build_dataset(n: int, seed: int, split: str, path=None, readable: bool = False) -> list[dict[str, Any]]:
    """Rows as in :func:`dataset_rows`; with ``path``, also written there as JSONL (UTF-8, one row per line)."""
    rows = dataset_rows(n, seed, split, readable=readable)
    if path is not None:
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                     encoding="utf-8")
    return rows


def page_for(s: dict[str, Any], url: str) -> str | None:
    """The page at ``url`` in this scenario, or None. See :func:`normalize_url` for what is tolerated."""
    return s["pages"].get(normalize_url(url))


def normalize_url(url: Any) -> str:
    """Strip surrounding whitespace, angle brackets and quotes, then trailing sentence punctuation and slashes.

    A prompt can put a URL right before a full stop ("... /item/x/2. Which one ..."), and a model that copies the stop
    should still get the page. No scenario URL ends in any of these characters, so this never merges two URLs.
    Scheme, host and path are otherwise matched exactly (case-sensitive)."""
    u = str(url).strip().strip("<>\"'`")
    return u.rstrip(".,;:!?)]}/")
