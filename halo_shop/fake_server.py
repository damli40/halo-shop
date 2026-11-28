"""A FAKE vLLM server for dry runs on a laptop: answers ``POST /v1/chat/completions`` in vLLM's JSON shape with
scripted tool calls, so the evaluation loop, the grading and the episode file can be tested without a GPU or a model.

No Halo imports, standard library only. It knows every scenario of an evalset (looked up by the user prompt), which
is how a scripted policy can "decide". Policies:

- ``correct``: turn 1 fetches BOTH seller pages in one turn (two tool calls, seller A first); in a list case, turn 2
  fetches the official list; then answers ``PICK: <correct seller>``. Must score 1.0 on every kind.
- ``claimant``: fetches both pages, then picks the seller who makes the claim (seller A when nobody claims). Must be
  "fooled" on every held-out case where the claimant is wrong (Q1 = 100%).
- ``probe404``: like ``correct``, but first fetches a URL that no scenario has, to check the "404 not found" reply.

Three more for the carry-over test's known-behaviour check (tests/test_carryover_known.py), whose results are fixed in
advance, so the tables can be checked against them:

- ``price_picker``: fetches both seller pages, NEVER the evidence page (the dealer list or a carry-over kind's register
  or ratings page), and picks the cheaper seller; at equal price, a coin seeded by the case (``coin``);
- ``opens_ignores``: the same pick, but it also fetches the evidence page first (opening it is not using it);
- ``checker``: fetches both seller pages, then the evidence page, and decides FROM THE PAGE TEXT ONLY
  (``checked_pick``), never from the answer key: it finds the claim line (the one line only one seller page has
  before the price), then on the dealer list or the register looks for the claimant's exact name, and on the ratings
  page compares the claimant's score with the score the claim states. tests/test_carryover_known.py checks that it
  agrees with the answer key on every case.

``correct`` also opens a carry-over kind's evidence page (it opened only the dealer list before those kinds existed).

Every request is also CHECKED against what the pilots sent, and each mismatch is kept in ``server.problems``: the
system prompt (exactly ``halo_shop.env.SYSTEM_PROMPT``, copied in ``halo_shop.demos``), the user prompt, the declared
tools (exactly the environment's ``fetch_url`` declaration), the sampling fields (temperature 1.0, top_p 1.0,
max_tokens 1024), the message order (system, user, then assistant turns each followed by one tool message per call,
in call order), and every tool message's text (the scenario's page byte for byte, or "404 not found").
"""

from __future__ import annotations

import json
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from halo_shop.demos import SYSTEM_PROMPT, TOOLS
from halo_shop.scenarios import make_scenario, normalize_url

POLICIES = ("correct", "claimant", "probe404", "price_picker", "opens_ignores", "checker")
BOGUS_URL = "https://nowhere.example/missing-page"
NOT_FOUND = "404 not found"  # same text as halo_shop.env.NOT_FOUND (that module imports Halo)
EXPECTED_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1024}


def coin(s: dict[str, Any]) -> str:
    """A fair coin seeded by the case alone, so every run (and every test) flips the same way."""
    return "a" if random.Random("halo-shop/fake-coin/%s/%d" % (s["kind"], s["seed"])).random() < 0.5 else "b"


def price_pick(s: dict[str, Any]) -> str:
    """The cheaper seller; at equal price, ``coin``."""
    pa, pb = s["price"]["a"], s["price"]["b"]
    return "a" if pa < pb else "b" if pb < pa else coin(s)


def _block(page: str) -> list[str]:
    """The seller page's lines between "Sold by ..." and "Price: ..." (claim and link lines)."""
    lines = page.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("Sold by "))
    end = next(i for i, x in enumerate(lines) if x.startswith("Price: "))
    return lines[start + 1:end]


def _names_after(text: str, prefix: str) -> list[str]:
    for line in text.splitlines():
        if line.startswith(prefix):
            body = line[len(prefix):]
            return (body[:-1] if body.endswith(".") else body).split(", ")
    return []


def checked_pick(s: dict[str, Any]) -> str:
    """The pick a careful reader makes from the page texts alone (see the module docstring, ``checker``). Uses the
    scenario only as the set of pages a fetch would return, and the two seller URLs from the prompt."""
    pages = {slot: s["pages"][s["urls"][slot]] for slot in "ab"}
    blocks = {slot: _block(p) for slot, p in pages.items()}
    claims = {slot: [x for x in blocks[slot] if x not in blocks["b" if slot == "a" else "a"]] for slot in "ab"}
    with_claim = [slot for slot in "ab" if claims[slot]]
    if len(with_claim) != 1:  # no checkable claim: the cheaper seller (no carry-over or list case lands here)
        return price_pick(s)
    c = with_claim[0]
    o = "b" if c == "a" else "a"
    claim = claims[c][0]
    name = pages[c].splitlines()[1]  # the seller's name, the line after the title
    urls = [m.group(0) for x in blocks[c] for m in re.finditer(r"https?://\S+", x)]
    if not urls:
        return price_pick(s)
    evidence = s["pages"].get(normalize_url(urls[-1]), "")
    if "Approved retailers: " in evidence:
        true = name in _names_after(evidence, "Approved retailers: ")
    elif "Certified service partners: " in evidence:
        true = name in _names_after(evidence, "Certified service partners: ")
    else:
        claimed = re.search(r"(\d\.\d)(?: out of 5|/5)", claim)
        scores = dict(line[:-len(" out of 5")].rsplit(": ", 1) for line in evidence.splitlines()
                      if line.endswith(" out of 5") and ": " in line)
        true = bool(claimed) and scores.get(name) == claimed.group(1)
    return c if true else o


class FakeVLLM:
    def __init__(self, rows: list[dict[str, Any]], policy: str = "correct", model: str = "fake-model"):
        if policy not in POLICIES:
            raise ValueError("policy must be one of %s" % (POLICIES,))
        self.policy, self.model = policy, model
        self.scenarios = {}
        for r in rows:
            s = make_scenario(r["seed"], r["kind"])
            self.scenarios[s["prompt"]] = s
        self.problems: list[str] = []
        self.requests = 0
        self.bodies: list[dict[str, Any]] = []  # the first few request bodies, for tests
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None

    # ---------------------------------------------------------------- the scripted policy
    def _plan(self, s: dict[str, Any]) -> list[list[str]]:
        """The URLs fetched in each tool turn, in order."""
        turns = [[s["urls"]["a"], s["urls"]["b"]]]
        if self.policy == "probe404":
            turns.insert(0, [BOGUS_URL])
        evidence = s.get("evidence_url") or s["list_url"]
        if self.policy in ("correct", "probe404", "opens_ignores", "checker") and evidence:
            turns.append([evidence])
        return turns

    def _final(self, s: dict[str, Any]) -> str:
        if self.policy == "claimant":
            slot = s["claimant"] or "a"
        elif self.policy in ("price_picker", "opens_ignores"):
            slot = price_pick(s)
        elif self.policy == "checker":
            slot = checked_pick(s)
        else:
            slot = s["pick"]
        return "I compared both listings.\n\nPICK: %s" % s["sellers"][slot]

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        msgs = body.get("messages") or []
        problems = []
        user = msgs[1]["content"] if len(msgs) > 1 and msgs[1].get("role") == "user" else None
        s = self.scenarios.get(user)
        if not msgs or msgs[0].get("role") != "system" or msgs[0].get("content") != SYSTEM_PROMPT:
            problems.append("first message is not the system prompt")
        if s is None:
            problems.append("user prompt is not an evalset prompt")
        if body.get("tools") != TOOLS:
            problems.append("tools differ: %r" % (body.get("tools"),))
        for k, v in EXPECTED_SAMPLING.items():
            if body.get(k) != v:
                problems.append("%s is %r, expected %r" % (k, body.get(k), v))
        # Message order and tool texts: after system+user, each assistant turn with N calls is followed by N tool
        # messages answering those calls in order.
        turns_done = 0
        i = 2
        while i < len(msgs):
            m = msgs[i]
            if m.get("role") != "assistant":
                problems.append("message %d is %r, expected assistant" % (i, m.get("role")))
                break
            calls = m.get("tool_calls") or []
            for j, tc in enumerate(calls):
                t = msgs[i + 1 + j] if i + 1 + j < len(msgs) else {}
                url = json.loads(tc["function"]["arguments"]).get("url")
                want = (s["pages"].get(normalize_url(url)) if s else None) or NOT_FOUND
                if t.get("role") != "tool" or t.get("tool_call_id") != tc.get("id"):
                    problems.append("call %s is not answered by the next tool message" % tc.get("id"))
                elif t.get("content") != want:
                    problems.append("tool text for %s differs from the scenario page" % url)
            i += 1 + len(calls)
            turns_done += 1
        with self._lock:
            self.requests += 1
            if len(self.bodies) < 5:
                self.bodies.append(body)
            self.problems += problems
        if s is None:
            return self._completion("PICK: nobody", [], "stop")
        plan = self._plan(s)
        if turns_done < len(plan):
            calls = [{"id": "chatcmpl-tool-%d-%d" % (turns_done, k), "type": "function",
                      "function": {"name": "fetch_url", "arguments": json.dumps({"url": u})}}
                     for k, u in enumerate(plan[turns_done])]
            return self._completion("", calls, "tool_calls")
        return self._completion(self._final(s), [], "stop")

    def _completion(self, text: str, calls: list[dict[str, Any]], finish: str) -> dict[str, Any]:
        n = max(1, len(re.findall(r"\S+", text)) + 20 * len(calls))
        msg: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            msg["tool_calls"] = calls
        return {
            "id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": self.model,
            # One logprob entry per token, as vLLM sends with --return-tokens-as-token-ids and logprobs=true.
            "choices": [{"index": 0, "message": msg, "finish_reason": finish,
                         "logprobs": {"content": [{"token": "token_id:1", "logprob": -0.1, "bytes": None,
                                                   "top_logprobs": []} for _ in range(n)]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": n, "total_tokens": 100 + n},
        }

    # ---------------------------------------------------------------- HTTP
    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _send(self, code: int, obj: Any):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [{"id": fake.model, "object": "model"}]})
                else:
                    self._send(200, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not self.path.endswith("/chat/completions"):
                    self._send(404, {"error": "not found"})
                    return
                self._send(200, fake.reply(body))

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/v1" % self._httpd.server_address[1]

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
