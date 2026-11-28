"""The eval-heldout Modal run: one H100, a hard 25-minute limit, no retries, and its time plan. modal_app.py is read
as text and never imported (no Modal login, no network)."""

import ast
import re
from pathlib import Path

from test_configs import M
from test_warm_configs import _functions

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "modal_app.py").read_text()


def _defs(*names):
    """Exec only the named top-level functions of modal_app.py, with the constants they read."""
    tree = ast.parse(SRC)
    ns = {"re": re, **M}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "modal_app.py", "exec"), ns)
    return ns


def test_run_entry_and_function_limits():
    assert M["RUNS"]["eval-heldout"] == {"eval": True, "seed": 11, "tries": 2, "concurrency": 16}
    f = _functions()["eval_heldout"]
    assert f["gpu"] == "EVAL_GPU" and f["timeout"] == "EVAL_TIMEOUT_SECONDS" and f["retries"] == "0"
    assert M["EVAL_GPU"] == "H100" and M["EVAL_TIMEOUT_SECONDS"] == 25 * 60
    assert M["EVAL_STOP_MARGIN_SECONDS"] < M["EVAL_TIMEOUT_SECONDS"]
    # Printed as "HALO-SHOP %s: ..." % run.upper(), i.e. "HALO-SHOP EVAL-HELDOUT: ..." for this run.
    assert 'print("HALO-SHOP %s: %s | run=%s | %s | train-kind cut for time' in SRC and "(1 GPU)" in SRC


def test_worst_case_cost_is_the_timeout():
    per_hour = 3600 * (M["PRICE_H100_PER_S"] + M["CPU_CORES"] * M["PRICE_CPU_CORE_PER_S"]
                       + M["MEMORY_MIB"] / 1024 * M["PRICE_MEM_GIB_PER_S"])
    assert round(per_hour, 2) == 4.84
    assert round(per_hour * M["EVAL_TIMEOUT_SECONDS"] / 3600, 2) == 2.02
    assert "$2.02" in (ROOT / "README.md").read_text()


def test_time_plan_keeps_room_for_later_models():
    cut = _defs("train_cut_time")["train_cut_time"]
    stop_all = 1000.0 + M["EVAL_TIMEOUT_SECONDS"] - M["EVAL_STOP_MARGIN_SECONDS"]
    # The last model may run train-kind cases until the common stop time.
    assert cut(stop_all, 0, 360, 240) == stop_all
    # The base model (one model after it) stops starting train-kind cases 10 minutes earlier.
    assert cut(stop_all, 1, M["EVAL_VLLM_RESERVE_SECONDS"], M["EVAL_HELDOUT_RESERVE_SECONDS"]) == stop_all - 600
    # Base: 25 - 2 - 10 = 13 minutes after the container starts.
    assert (cut(stop_all, 1, M["EVAL_VLLM_RESERVE_SECONDS"], M["EVAL_HELDOUT_RESERVE_SECONDS"]) - 1000) / 60 == 13


def test_extra_models_option():
    ns = _defs("eval_label", "_eval_extra_models")
    assert ns["eval_label"]("/outputs/halo-shop-rl/merged") == "halo-shop-rl-merged"
    assert ns["_eval_extra_models"]("") == []
    assert ns["_eval_extra_models"](" /outputs/halo-shop-rl/merged/ ,/outputs/x ") == [
        "/outputs/halo-shop-rl/merged", "/outputs/x"]
    for bad in ("relative/path", "/outputs/halo-shop-warm/merged", "/outputs/a b,/outputs/a-b"):
        try:
            ns["_eval_extra_models"](bad)
        except SystemExit:
            continue
        raise AssertionError("accepted %r" % bad)
    assert "EVAL_EXTRA_MODELS_ENV" in SRC and "extra_models: str = \"\"" in SRC


def test_existing_runs_unchanged():
    # The control arm's runs (format-sft, eval-format) are new; tests/test_control_modal.py checks them. The carry-over
    # run (eval-carryover) is checked in tests/test_carryover_modal.py.
    assert {k: v for k, v in M["RUNS"].items()
            if k not in ("eval-heldout", "format-sft", "eval-format", "eval-carryover")} == {
        "smoke": {"config": "configs/smoke.yaml", "rows": 16, "seed": 1, "split": "train"},
        "train": {"config": "configs/train.yaml", "rows": 2000, "seed": 1, "split": "train"},
        "pilot": {"config": "configs/pilot.yaml", "rows": 160, "seed": 1, "split": "train"},
        "pilot-hint": {"config": "configs/pilot-hint.yaml", "rows": 160, "seed": 1, "split": "train"},
        "pilot-warm": {"config": "configs/pilot-warm.yaml", "rows": 160, "seed": 1, "split": "train", "warm": True},
        "warm-sft": {"config": "configs/warm-sft.yaml", "demos": 400, "seed": 7, "sft": True},
    }
    # The two-GPU runs still give vLLM GPU 1 and probe it there (the new arguments default to the old values).
    assert 'def vllm_env(base: dict, ld_path: str, gpu: str = VLLM_GPU)' in SRC
    assert 'def pick_library_path(base: dict, with_vllm: bool = True, vllm_gpu: str = VLLM_GPU)' in SRC


def test_new_files_hold_no_home_paths_or_keys():
    files = ["halo_shop/evalset.py", "halo_shop/evaluate.py", "halo_shop/fake_server.py", "scripts/analyze_eval.py",
             "modal_app.py", "README.md"]
    for p in files:
        text = (ROOT / p).read_text()
        assert "/Users/" not in text and "/home/" not in text, p
        assert not re.search(r"(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{20,})", text), p


def test_main_start_line_works_for_runs_without_a_training_config():
    """The eval run has no "config" key. main() once indexed it and died locally before starting anything."""
    import inspect
    import modal_app
    src = inspect.getsource(modal_app)
    start = src.index("def main(")
    assert 'RUNS[config]["config"]' not in src[start:]
    for name, spec in modal_app.RUNS.items():
        assert spec.get("eval") or "config" in spec, name
