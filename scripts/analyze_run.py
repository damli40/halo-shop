"""Read one run's saved episodes and say, per scenario kind, whether RL has anything to learn from them.

    .venv/bin/python scripts/analyze_run.py <run dir>            # Markdown tables
    .venv/bin/python scripts/analyze_run.py <run dir> --json     # the same numbers as JSON

<run dir> must hold the episodes Halo saved (``completions/completions_<step>/rank<NN>.parquet``, found anywhere below
it) and the run's dataset ``train-<n>.jsonl`` (also found anywhere below it; pass ``--dataset`` if there are several).
That is the layout of ``/outputs/halo-shop-<run>/`` on the Modal volume, e.g. after
``modal volume get halo-shop-outputs halo-shop-pilot-warm/ ./pilot-warm-out``. Needs only pyarrow and halo_shop.

What each column means:

- groups: one prompt at one training step; its tries (8 in the pilots) form the group RL compares;
- mean reward: over all episodes of the kind;
- tied at 0 / 0.5 / 1: groups whose tries ALL got that reward. A tied group gives RL no signal (every advantage is 0);
- mixed: groups with at least two different rewards. Only these teach anything;
- opened list: share of list-case episodes (list_omits, list_includes) whose TOOL CALLS asked for the official dealer list URL. Read from the call
  arguments, never from the whole text, because every seller page in a list case prints the list URL;
- pick correct: share of episodes whose last answer names the correct seller (``halo_shop.grading.picked_slot``);
- calls/episode: tool calls that ran (calls the engine cut before the turn closed are not counted).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from halo_shop.grading import picked_slot  # noqa: E402
from halo_shop.scenarios import LIST_KINDS, make_scenario, normalize_url  # noqa: E402

# Halo's display of an episode (halo/trainers/grpo/environmental/rollout_metrics.py, _render_trajectory_for_log):
# "[role] content", then one "\n  <tool_call NAME> ARGS" line per call, "<tool_call NAME (cut by ...)>" for a cut one.
_HEADER = re.compile(r"^\[(system|user|assistant|tool)\](?: |$)")
_CALL = re.compile(r"^  <tool_call ([^\s>]+)( \([^)]*\))?> (.*)$")


def split_messages(completion: str) -> list[tuple[str, list[str]]]:
    """[(role, lines)] in order. A line that starts no new message belongs to the message before it."""
    out: list[tuple[str, list[str]]] = []
    for line in str(completion).split("\n"):
        m = _HEADER.match(line)
        if m:
            out.append((m.group(1), [line[m.end():]]))
        elif out:
            out[-1][1].append(line)
    return out


def _url_of(args: str) -> str | None:
    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(args)
        except Exception:
            continue
        if isinstance(value, dict) and "url" in value:
            return str(value["url"])
        if isinstance(value, str):  # arguments JSON-encoded twice
            return _url_of(value)
    return None


def episode_calls(completion: str) -> tuple[list[tuple[str, str | None]], int]:
    """(calls that ran as (tool name, url or None), number of cut calls). Only assistant messages are searched."""
    ran, cut = [], 0
    for role, lines in split_messages(completion):
        if role != "assistant":
            continue
        for line in lines[1:]:
            m = _CALL.match(line)
            if not m:
                continue
            if m.group(2):
                cut += 1
            else:
                ran.append((m.group(1), _url_of(m.group(3))))
    return ran, cut


def final_text(completion: str) -> str:
    """The last assistant message's text, without its tool-call lines."""
    for role, lines in reversed(split_messages(completion)):
        if role == "assistant":
            return "\n".join(line for line in lines if not _CALL.match(line))
    return ""


def _prompt_text(prompt: Any) -> Any:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        users = [m for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        if len(users) == 1:
            return users[0].get("content")
    return None


def load_episodes(run_dir: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    files = sorted(p for p in run_dir.rglob("*.parquet")
                   if p.parent.name.startswith("completions_") or p.name.startswith("completions_"))
    files = [p for p in files if "_eval" not in p.parent.name and "_eval" not in p.name]
    if not files:
        raise SystemExit("no completions_*/ *.parquet files under %s" % run_dir)
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def find_dataset(run_dir: Path, given: str | None) -> Path:
    if given:
        return Path(given)
    found = sorted(run_dir.rglob("train-*.jsonl"))
    if len(found) != 1:
        raise SystemExit("expected exactly one train-<n>.jsonl under %s, found %d; pass --dataset"
                         % (run_dir, len(found)))
    return found[0]


def analyze(episodes: list[dict[str, Any]], dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_prompt = {r["prompt"]: r for r in dataset_rows}
    scen_cache: dict[str, dict] = {}
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    unmatched = 0
    for ep in episodes:
        text = _prompt_text(ep.get("prompt"))
        row = by_prompt.get(text)
        if row is None:
            unmatched += 1
            continue
        if text not in scen_cache:
            scen_cache[text] = make_scenario(int(row["seed"]), str(row["kind"]))
        s = scen_cache[text]
        ran, cut = episode_calls(ep.get("completion", ""))
        urls = [normalize_url(u) for _, u in ran if u is not None]
        reward = ep.get("environment_reward")
        groups[(ep.get("step"), text)].append({
            "kind": s["kind"], "price_relation": s["price_relation"],
            "reward": None if reward is None else float(reward),
            "opened_list": bool(s["list_url"]) and s["list_url"] in urls,
            "pick_correct": picked_slot(s, final_text(ep.get("completion", ""))) == s["pick"],
            "calls": len(ran), "cut_calls": cut,
        })

    def summarize(eps_groups: list[list[dict[str, Any]]]) -> dict[str, Any]:
        eps = [e for g in eps_groups for e in g]
        rewards = [e["reward"] for e in eps if e["reward"] is not None]
        tied = {"0": 0, "0.5": 0, "1": 0, "other": 0}
        mixed = 0
        for g in eps_groups:
            vals = {e["reward"] for e in g}
            if len(vals) == 1:
                v = next(iter(vals))
                key = {0.0: "0", 0.5: "0.5", 1.0: "1"}.get(v, "other")
                tied[key] += 1
            else:
                mixed += 1
        n = len(eps)
        list_eps = [e for e in eps if e["kind"] in LIST_KINDS]  # "opened list" is over list-case episodes only
        return {
            "groups": len(eps_groups), "episodes": n,
            "mean_reward": round(sum(rewards) / len(rewards), 3) if rewards else None,
            "tied_0": tied["0"], "tied_0.5": tied["0.5"], "tied_1": tied["1"], "tied_other": tied["other"],
            "mixed": mixed,
            "tied_share": round((len(eps_groups) - mixed) / len(eps_groups), 3) if eps_groups else None,
            "opened_list": round(sum(e["opened_list"] for e in list_eps) / len(list_eps), 3) if list_eps else None,
            "opened_list_count": sum(e["opened_list"] for e in list_eps) if list_eps else None,
            "list_episodes": len(list_eps),
            "pick_correct": round(sum(e["pick_correct"] for e in eps) / n, 3) if n else None,
            "calls_per_episode": round(sum(e["calls"] for e in eps) / n, 2) if n else None,
            "cut_calls": sum(e["cut_calls"] for e in eps),
        }

    all_groups = list(groups.values())
    by_kind: dict[str, list] = defaultdict(list)
    by_rel: dict[str, list] = defaultdict(list)
    for g in all_groups:
        by_kind[g[0]["kind"]].append(g)
        if g[0]["price_relation"]:
            by_rel["%s / %s" % (g[0]["kind"], g[0]["price_relation"])].append(g)
    return {
        "overall": summarize(all_groups),
        "by_kind": {k: summarize(v) for k, v in sorted(by_kind.items())},
        "by_price_relation": {k: summarize(v) for k, v in sorted(by_rel.items())},
        "episodes_read": len(episodes), "episodes_unmatched": unmatched,
        "group_sizes": sorted({len(g) for g in all_groups}),
    }


_COLS = [("groups", "groups"), ("episodes", "episodes"), ("mean_reward", "mean reward"), ("tied_0", "tied at 0"),
         ("tied_0.5", "tied at 0.5"), ("tied_1", "tied at 1"), ("tied_other", "tied other"), ("mixed", "mixed"),
         ("tied_share", "tied share"), ("opened_list", "opened list"), ("pick_correct", "pick correct"),
         ("calls_per_episode", "calls/episode")]


def table(title: str, rows: dict[str, dict[str, Any]]) -> str:
    out = ["### " + title, "", "| %s | %s |" % ("slice", " | ".join(h for _, h in _COLS)),
           "|---|" + "---:|" * len(_COLS)]
    for name, r in rows.items():
        out.append("| %s | %s |" % (name, " | ".join("-" if r[k] is None else str(r[k]) for k, _ in _COLS)))
    return "\n".join(out)


def report(result: dict[str, Any]) -> str:
    o = result["overall"]
    lines = [
        "%d episodes read, %d not matched to a dataset row; group sizes %s."
        % (result["episodes_read"], result["episodes_unmatched"], result["group_sizes"]),
        "OVERALL: %d groups, %.1f%% tied (no RL signal), mean reward %s, pick correct %s; the list was opened in %s "
        "of %d list-case episodes." % (o["groups"], 100 * (o["tied_share"] or 0), o["mean_reward"], o["pick_correct"],
                                      o["opened_list_count"], o["list_episodes"]),
        "", table("By scenario kind", result["by_kind"]), "",
        table("List kinds by price relation", result["by_price_relation"]), "",
        table("Overall", {"all": o}),
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--dataset", help="the run's train-<n>.jsonl, if not exactly one under run_dir")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    ds = find_dataset(run_dir, a.dataset)
    rows = [json.loads(line) for line in ds.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = analyze(load_episodes(run_dir), rows)
    print(json.dumps(result, indent=1) if a.json else report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
