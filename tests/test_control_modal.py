"""The control arm's two Modal runs (format-sft, eval-format): one H100 each, hard 12 and 15 minute limits, no
retries, their own folders, the same evalset as eval-heldout. modal_app.py is read as text and never imported (no
Modal login, no network), except one test that imports it the way the earlier eval test does."""

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest

from halo_shop.evalset import build_evalset
from test_configs import M
from test_warm_configs import _functions

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "modal_app.py").read_text()
EVIDENCE_EVALSET = ROOT / "evidence" / "eval-heldout-20261128-014417" / "evalset.jsonl"


def _defs(*names, **extra):
    """Exec only the named top-level functions of modal_app.py, with the constants they read."""
    tree = ast.parse(SRC)
    ns = {"re": re, "json": json, "hashlib": hashlib, "Path": Path, **M, **extra}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "modal_app.py", "exec"), ns)
    return ns


def per_hour(gpus=1):
    return 3600 * (gpus * M["PRICE_H100_PER_S"] + M["CPU_CORES"] * M["PRICE_CPU_CORE_PER_S"]
                   + M["MEMORY_MIB"] / 1024 * M["PRICE_MEM_GIB_PER_S"])


def test_runs_table():
    assert M["RUNS"]["format-sft"] == {"config": "configs/format-sft.yaml", "demos": 400, "seed": 17, "sft": True,
                                       "set": "format"}
    e, h = M["RUNS"]["eval-format"], M["RUNS"]["eval-heldout"]
    assert e == {"eval": True, "seed": 11, "tries": 2, "concurrency": 16, "only": "format",
                 "evalset_ids_sha256": M["HELDOUT_EVALSET_IDS_SHA256"]}
    # The same evalset builder seed, tries and concurrency as the held-out test it is compared with.
    assert (e["seed"], e["tries"], e["concurrency"]) == (h["seed"], h["tries"], h["concurrency"])


def test_function_limits_gpus_and_retries():
    f = _functions()
    assert f["format_sft"]["gpu"] == "SFT_GPU" and f["format_sft"]["timeout"] == "FORMAT_SFT_TIMEOUT_SECONDS"
    assert f["eval_format"]["gpu"] == "EVAL_GPU" and f["eval_format"]["timeout"] == "EVAL_FORMAT_TIMEOUT_SECONDS"
    assert all(v["retries"] == "0" for v in f.values())
    assert M["SFT_GPU"] == M["EVAL_GPU"] == "H100"  # ONE H100 each
    assert M["FORMAT_SFT_TIMEOUT_SECONDS"] == 12 * 60 and M["EVAL_FORMAT_TIMEOUT_SECONDS"] == 15 * 60
    # The existing functions keep their limits.
    assert f["warm_sft"]["timeout"] == "SFT_TIMEOUT_SECONDS" and M["SFT_TIMEOUT_SECONDS"] == 25 * 60
    assert f["eval_heldout"]["timeout"] == "EVAL_TIMEOUT_SECONDS" and M["EVAL_TIMEOUT_SECONDS"] == 25 * 60


def test_internal_stop_points_leave_room_to_merge_inside_twelve_minutes():
    """SFT is stopped 5 min before the hard limit, i.e. at minute 7, so a merge (warm-sft's whole run, merge
    included, took 2.9 min) still finishes inside 12; the merge itself is given the time left minus 90 s."""
    limit, margin = M["FORMAT_SFT_TIMEOUT_SECONDS"], M["FORMAT_SFT_MERGE_MARGIN_SECONDS"]
    assert margin == 5 * 60 and (limit - margin) / 60 == 7
    assert "_sft_run(run, run_id, FORMAT_SFT_TIMEOUT_SECONDS, FORMAT_SFT_MERGE_MARGIN_SECONDS)" in SRC
    assert "_sft_run(run, run_id, SFT_TIMEOUT_SECONDS, SFT_MERGE_MARGIN_SECONDS)" in SRC
    assert "timeout=max(60, int(hard_end - time.time() - 90))" in SRC
    # eval-format: one model, so its train-kind cut is the common stop time, 13 minutes after start.
    cut = _defs("train_cut_time")["train_cut_time"]
    stop_all = 1000.0 + M["EVAL_FORMAT_TIMEOUT_SECONDS"] - M["EVAL_STOP_MARGIN_SECONDS"]
    assert (cut(stop_all, 0, M["EVAL_VLLM_RESERVE_SECONDS"], M["EVAL_HELDOUT_RESERVE_SECONDS"]) - 1000) / 60 == 13


def test_worst_case_costs_are_the_timeouts_and_match_the_readme():
    assert round(per_hour(), 2) == 4.84
    assert round(per_hour() * M["FORMAT_SFT_TIMEOUT_SECONDS"] / 3600, 2) == 0.97
    assert round(per_hour() * M["EVAL_FORMAT_TIMEOUT_SECONDS"] / 3600, 2) == 1.21
    readme = (ROOT / "README.md").read_text()
    for figure in ("$4.84", "$0.97", "$1.21", "$2.18"):
        assert figure in readme, figure


def test_own_folders_never_the_warm_model():
    assert M["FORMAT_MERGED_DIR"] == "/outputs/halo-shop-format/merged" != M["WARM_MERGED_DIR"]
    assert M["FORMAT_MARKER"] == "halo-shop-format-sft.json" != M["WARM_MARKER"]
    assert '"format-sft": (FORMAT_MERGED_DIR, FORMAT_MARKER, format_model_problem)' in SRC
    assert '"warm-sft": (WARM_MERGED_DIR, WARM_MARKER, warm_model_problem)' in SRC
    assert 'return _eval_run(run, run_id, [("format", FORMAT_MERGED_DIR)], EVAL_FORMAT_TIMEOUT_SECONDS)' in SRC


def test_evalset_ids_are_eval_heldouts():
    ns = _defs("evalset_ids_sha256")
    assert ns["evalset_ids_sha256"](EVIDENCE_EVALSET) == M["HELDOUT_EVALSET_IDS_SHA256"]
    rows = build_evalset(M["RUNS"]["eval-format"]["seed"])
    assert [r["id"] for r in rows] == [json.loads(x)["id"] for x in EVIDENCE_EVALSET.read_text().splitlines()]
    assert hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest() == M["HELDOUT_EVALSET_IDS_SHA256"]


def test_missing_model_messages(tmp_path):
    ns = _defs("merged_model_problem", "warm_model_problem", "format_model_problem")
    why = ns["format_model_problem"](str(tmp_path / "nothing"))
    assert why == ("the control (format-sft) model is missing: %s has no halo-shop-format-sft.json. Run `modal run "
                   "modal_app.py --config format-sft` first and wait for 'HALO-SHOP FORMAT-SFT: PASS'."
                   % (tmp_path / "nothing"))
    # warm-sft's message is word for word what it was before the refactor.
    assert ns["warm_model_problem"](str(tmp_path / "w")) == (
        "the warm-start model is missing: %s has no halo-shop-warm-sft.json. Run `modal run modal_app.py --config "
        "warm-sft` first and wait for 'HALO-SHOP WARM-SFT: PASS'." % (tmp_path / "w"))
    d = tmp_path / "half"
    d.mkdir()
    (d / "halo-shop-format-sft.json").write_text("{}")
    assert "is incomplete" in ns["format_model_problem"](str(d))
    for n in ("config.json", "tokenizer_config.json", "model.safetensors"):
        (d / n).write_text("x")
    assert ns["format_model_problem"](str(d)) is None
    # The container fails fast: no runnable model raises before any download or vLLM start; and locally first.
    assert 'raise Stop(stage, "no model to score: " + "; ".join(problems))' in SRC
    assert SRC.index("no model to score") < SRC.index('stage = "model_download"\n        say("STAGE model_download (%s; '
                                                      'skipped if cached)" % MODEL)\n        run_checked(["python", '
                                                      '"-c", "from huggingface_hub import snapshot_download; print(')
    assert "the control model is missing" in SRC and "_local_format_check()" in SRC


def test_dispatch_and_verdict_lines():
    ns = _defs("_function_for", eval_heldout="EH", eval_format="EF", warm_sft="WS", format_sft="FS",
               train_pilot_warm="PW", train="T")
    f = ns["_function_for"]
    assert f("format-sft") == ("FS", "H100", 12 * 60)
    assert f("eval-format") == ("EF", "H100", 15 * 60)
    assert f("warm-sft") == ("WS", "H100", 25 * 60) and f("eval-heldout") == ("EH", "H100", 25 * 60)
    assert f("pilot-warm")[0] == "PW" and f("smoke")[0] == "T"
    # One print per kind of run, named by run.upper(): WARM-SFT / FORMAT-SFT and EVAL-HELDOUT / EVAL-FORMAT.
    assert SRC.count('print("HALO-SHOP %s: %s | run=%s | stage=%s | steps=%s') == 1
    assert SRC.count('print("HALO-SHOP %s: %s | run=%s | %s | train-kind cut for time') == 1
    assert "eval-format".upper() == "EVAL-FORMAT" and "format-sft".upper() == "FORMAT-SFT"
    assert 'if extras and config != "eval-heldout":' in SRC


def test_modal_app_imports_and_every_run_has_a_function():
    modal_app = pytest.importorskip("modal_app")
    for name in modal_app.RUNS:
        fn, gpu, limit = modal_app._function_for(name)
        assert limit in (modal_app.TIMEOUT_SECONDS, modal_app.PILOT_WARM_TIMEOUT_SECONDS,
                         modal_app.SFT_TIMEOUT_SECONDS, modal_app.EVAL_TIMEOUT_SECONDS,
                         modal_app.FORMAT_SFT_TIMEOUT_SECONDS, modal_app.EVAL_FORMAT_TIMEOUT_SECONDS,
                         modal_app.EVAL_CARRYOVER_TIMEOUT_SECONDS), name
    assert modal_app.SFT_TARGETS["format-sft"][0] == modal_app.FORMAT_MERGED_DIR
