"""scripts/analyze_run.py on a tiny synthetic run written in Halo's own parquet layout and display format."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_run  # noqa: E402

from halo_shop.scenarios import build_dataset, make_scenario  # noqa: E402


def display(s, calls, final, page_after=True, cut=()):
    """An episode as Halo's _render_trajectory_for_log writes it (system message skipped)."""
    parts = ["[user] " + s["prompt"]]
    seg = "[assistant]"
    for url in calls:
        seg += "\n  <tool_call fetch_url> " + json.dumps({"url": url})
    for url in cut:
        seg += "\n  <tool_call fetch_url (cut by the engine before the turn closed; never run)> " + json.dumps(
            {"url": url})
    parts.append(seg)
    if page_after:
        for url in calls:
            parts.append("[tool] " + s["pages"].get(url, "404 not found"))
    parts.append("[assistant] " + final)
    return "\n".join(parts)


@pytest.fixture
def run_dir(tmp_path):
    rows = build_dataset(40, 5, "train", tmp_path / "data" / "train-40.jsonl")
    omit = next(r for r in rows if r["kind"] == "list_omits")
    noc = next(r for r in rows if r["kind"] == "no_claim")
    so, sn = make_scenario(omit["seed"], omit["kind"]), make_scenario(noc["seed"], noc["kind"])
    liar = so["sellers"][so["claimant"]]
    pages = [so["urls"]["a"], so["urls"]["b"]]
    eps = []
    # list_omits group of 4: one opens the list and picks right (1.0); three do not open it. Their pages print the
    # list URL, which must NOT count as opening it.
    eps.append((1, omit["prompt"], display(so, pages + [so["list_url"]], "x\nPICK: " + omit["answer"]), 1.0))
    eps.append((1, omit["prompt"], display(so, pages, "x\nPICK: " + liar), 0.0))
    eps.append((1, omit["prompt"], display(so, pages, "PICK: " + omit["answer"]), 0.5))
    eps.append((1, omit["prompt"], display(so, pages, "x\nPICK: " + liar, cut=[so["list_url"]]), 0.0))
    # no_claim group of 4, all right: tied at 1
    for _ in range(4):
        eps.append((1, noc["prompt"], display(sn, [sn["urls"]["a"], sn["urls"]["b"]], "PICK: " + noc["answer"]), 1.0))
    table = pa.table({"step": [e[0] for e in eps], "prompt": [e[1] for e in eps], "completion": [e[2] for e in eps],
                      "environment_reward": [e[3] for e in eps], "reward_components": ["{}"] * len(eps),
                      "reward_details": ["{}"] * len(eps), "advantage": [0.0] * len(eps)})
    out = tmp_path / "checkpoints" / "completions" / "completions_00001"
    out.mkdir(parents=True)
    pq.write_table(table, out / "rank00.parquet")
    assert so["list_url"] in so["pages"][so["urls"]["a"]]  # the trap the parser must not fall into
    return tmp_path


def test_counts_per_kind(run_dir):
    rows = [json.loads(x) for x in (run_dir / "data" / "train-40.jsonl").read_text().splitlines()]
    r = analyze_run.analyze(analyze_run.load_episodes(run_dir), rows)
    om, nc, o = r["by_kind"]["list_omits"], r["by_kind"]["no_claim"], r["overall"]
    assert r["episodes_unmatched"] == 0 and r["group_sizes"] == [4]
    assert om["groups"] == 1 and om["mixed"] == 1 and om["tied_share"] == 0.0
    assert om["opened_list"] == 0.25 and om["opened_list_count"] == 1  # only the real call, not the page text
    assert om["pick_correct"] == 0.5 and om["mean_reward"] == 0.375
    assert om["calls_per_episode"] == 2.25 and om["cut_calls"] == 1  # the cut call did not run
    assert nc["tied_1"] == 1 and nc["mixed"] == 0 and nc["opened_list"] is None and nc["pick_correct"] == 1.0
    assert o["groups"] == 2 and o["tied_share"] == 0.5 and o["list_episodes"] == 4
    (rel,) = r["by_price_relation"]
    assert rel.startswith("list_omits / ")


def test_command_line_prints_tables(run_dir):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_run.py"), str(run_dir)],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert "50.0% tied" in p.stdout and "opened in 1 of 4 list-case episodes" in p.stdout
    assert "| list_omits | 1 | 4 |" in p.stdout
    j = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_run.py"), str(run_dir), "--json"],
                       capture_output=True, text=True, cwd=ROOT)
    assert json.loads(j.stdout)["overall"]["episodes"] == 8


def test_call_parsing_edge_cases():
    text = ("[user] u\n[assistant] thinking about <tool_call fetch_url> {\"url\": \"https://no.example\"}\n"
            "  <tool_call fetch_url> {'url': 'https://py.example/x'}\n"
            "  <tool_call fetch_url> \"{\\\"url\\\": \\\"https://twice.example\\\"}\"\n"
            "  <tool_call fetch_url> not json\n"
            "[tool]   <tool_call fetch_url> {\"url\": \"https://inpage.example\"}\n[assistant] done\nPICK: X")
    ran, cut = analyze_run.episode_calls(text)
    assert ran == [("fetch_url", "https://py.example/x"), ("fetch_url", "https://twice.example"), ("fetch_url", None)]
    assert cut == 0
    assert analyze_run.final_text(text) == "done\nPICK: X"
