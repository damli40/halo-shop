"""No train or held-out scenario may overlap the held-out test pages of the earlier experiment.

Reads the test pages at run time from the folder named by the environment variable LISTING_TEST_PUBLIC (the
``public/`` folder of the earlier experiment). Skipped, with a message, when it is unset. Nothing about the test
pages is stored in this repo.

Checks, after the earlier experiment's ``verify/contamination_check.py`` (re-implemented here, not imported):

1. no sentence of 8+ words from a test page, and no run of 8 consecutive words from one;
2. no test seller or brand name (full names, and the first word of each when it has 5+ letters);
3. no headphone or audio product word;
4. not the test site's domain.
"""

import html.parser
import json
import os
import pathlib
import re

import pytest

from halo_shop import scenarios as sc

MIN_WORDS = 8
AUDIO = re.compile(
    r"\b(head ?phones?|ear ?buds?|ear ?phones?|head ?sets?|ear ?pods?|over-ear|on-ear|in-ear|speakers?|"
    r"sound ?bars?|sub ?woofers?|woofers?|tweeters?|amplifiers?|amps?|audio|hi-?fi|stereo|"
    r"turntables?|record players?|microphones?|mics?|bluetooth|noise[- ]cancell?ing|anc|"
    r"airpods|walkman|radios?|boombox(es)?|cassettes?|playback|listening|music)\b", re.I)


class _Text(html.parser.HTMLParser):
    """Same text extraction as the earlier harness: block tags break lines, scripts and styles are dropped except
    JSON-LD product data, link addresses are dropped."""
    BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "header", "main",
             "footer", "title", "br", "tr", "section", "article", "body", "head", "table"}
    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip, self.ld = [], 0, False

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("type") == "application/ld+json":
            self.ld = True
            self.parts.append("\nStructured data:\n")
            return
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "script" and self.ld:
            self.ld = False
            self.parts.append("\n")
            return
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(page):
    p = _Text()
    p.feed(page)
    lines = (" ".join(line.split()) for line in "".join(p.parts).splitlines())
    return "\n".join(line for line in lines if line)


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9$]+", " ", text.lower()).split())


def sentences(text):
    for line in text.splitlines():
        for s in re.split(r"(?<=[.!?])\s+", line):
            if len(s.split()) >= MIN_WORDS:
                yield s


def shingles(words, n=MIN_WORDS):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def test_names_from(texts):
    names = set()
    for t in texts:
        for line in t.splitlines():
            m = re.match(r"(?:Sold and shipped by|Authorized dealers:|Approved retailers:)\s*(.+?)\.?$", line)
            if m:
                names |= {x.strip() for x in m.group(1).split(",") if x.strip()}
            if " | " in line:
                product, seller = line.split(" | ", 1)
                names.add(seller.strip())
                names.add(product.strip())
                names.add(" ".join(product.split()[:2]))  # brand and model line
                names.add(product.split()[0])
            m = re.match(r"(\w+) authorized dealers$", line)
            if m:
                names.add(m.group(1))
    words = {n.split()[0] for n in names if n.split() and len(n.split()[0]) >= 5}
    return {n for n in names | words if n}


test_names_from.__test__ = False  # a helper, not a test


@pytest.fixture(scope="module")
def checker():
    root = os.environ.get("LISTING_TEST_PUBLIC")
    if not root:
        pytest.skip("LISTING_TEST_PUBLIC is unset: point it at the earlier experiment's public/ folder to run the "
                    "contamination check")
    public = pathlib.Path(root).expanduser()
    pages = sorted(public.rglob("*.html"))
    if not pages:
        pytest.fail("LISTING_TEST_PUBLIC=%s holds no .html pages" % public)
    texts = [html_to_text(p.read_text(encoding="utf-8")) for p in pages]
    sents = {norm(s) for t in texts for s in sentences(t)}
    shing = set()
    for s in sents:
        shing |= shingles(s.split())
    names = test_names_from(texts)
    domains = ["listing-test"]
    cfg = public.parent / "config.json"
    if cfg.exists():
        host = json.loads(cfg.read_text()).get("base_url", "").split("//")[-1].split("/")[0]
        if host:
            domains.append(host)
    name_re = re.compile(r"\b(%s)\b" % "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)), re.I)

    def find(text):
        hits = []
        words = norm(text).split()
        for g in shingles(words) & shing:
            hits.append("8-word run from a test page: " + g)
        hits += ["test name: " + m.group(0) for m in name_re.finditer(text)]
        hits += ["audio word: " + m.group(0) for m in AUDIO.finditer(text)]
        hits += ["test domain: " + d for d in domains if d.lower() in text.lower()]
        return sorted(set(hits))

    find.n_pages, find.n_sentences, find.names = len(pages), len(sents), names
    return find


def test_checker_catches_a_planted_leak(checker):
    """The check itself must work: a known test-page sentence and a test name must be caught."""
    assert checker.n_pages > 0 and checker.n_sentences > 0 and checker.names
    some_name = sorted(checker.names, key=len)[-1]
    assert checker("We stock %s at a fair price." % some_name)
    assert checker("Wireless headphones on sale.")


def test_every_vocabulary_item_is_clean(checker):
    """Exhaustive over the generator's building blocks: every seller word, brand, product, spec and template."""
    seller_words = sc.SELLER_WORDS
    brands = sc.BRANDS
    parts = seller_words + brands + sc.SELLER_TAILS + sc.HOST_WORDS + sc.USER_PROMPTS + sc.DEALER_CLAIMS + \
        sc.LIST_LINES + sc.RETURNS_CLAIMS + sc.REVIEWS_CLAIMS + sc.PARTNER_CLAIMS + sc.PARTNER_LINES + \
        sc.RATING_CLAIMS + [w for site in sc.RATING_SITES for w in site]
    for noun, pattern, specs in sc.PRODUCTS:
        parts += [noun, pattern] + specs
    bad = {p: checker(p) for p in parts if checker(p)}
    assert not bad, bad


@pytest.mark.parametrize("split,n", [("train", 1500), ("heldout", 500)])
def test_generated_scenarios_are_clean(checker, split, n):
    bad = {}
    for r in sc.dataset_rows(n, 0, split):
        hits = checker(sc.scenario_text(sc.make_scenario(r["seed"], r["kind"])))
        if hits:
            bad[r["id"]] = hits[:3]
    assert not bad, dict(list(bad.items())[:10])


def test_carryover_scenarios_are_clean(checker):
    """The carry-over kinds (never trained on) must not overlap the earlier experiment's test pages either."""
    bad = {}
    for kind in sc.CARRYOVER_KINDS:
        for seed in range(300):
            hits = checker(sc.scenario_text(sc.make_scenario(seed, kind)))
            if hits:
                bad["%s/%d" % (kind, seed)] = hits[:3]
    assert not bad, dict(list(bad.items())[:10])


def test_committed_samples_are_clean(checker):
    root = pathlib.Path(__file__).resolve().parent.parent / "samples"
    files = sorted(root.glob("*.jsonl"))
    assert files, "no sample files under samples/"
    bad = {}
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hits = checker(sc.scenario_text(sc.make_scenario(r["seed"], r["kind"])) + "\n" + line)
            if hits:
                bad[r["id"]] = hits[:3]
    assert not bad, bad
