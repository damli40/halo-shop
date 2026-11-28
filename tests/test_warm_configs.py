"""The warm start's two YAMLs (configs/warm-sft.yaml, configs/pilot-warm.yaml) and their Modal runs agree with each
other, with the RL pilot, and with the hard time limits. modal_app.py is read as text (never imported)."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from test_configs import M  # modal_app.py's constants, parsed without importing it

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "configs" / "warm-sft.yaml"
PILOT = ROOT / "configs" / "pilot.yaml"
PILOT_WARM = ROOT / "configs" / "pilot-warm.yaml"


def load(p):
    return yaml.safe_load(p.read_text())


def test_runs_table():
    assert M["RUNS"]["warm-sft"] == {"config": "configs/warm-sft.yaml", "demos": 400, "seed": 7, "sft": True}
    assert M["RUNS"]["pilot-warm"] == {"config": "configs/pilot-warm.yaml", "rows": 160, "seed": 1, "split": "train",
                                       "warm": True}
    for name in ("smoke", "train", "pilot", "pilot-hint"):  # the earlier runs are unchanged
        assert set(M["RUNS"][name]) == {"config", "rows", "seed", "split"}


def test_sft_config():
    cfg, rl = load(SFT), load(PILOT)
    assert cfg["model_name_or_path"] == M["MODEL"] == rl["model_name_or_path"]
    (dataset,) = cfg["dataset"]
    assert dataset.startswith(M["VOLUME_MOUNT"] + "/") and dataset.endswith("/demos-%d.jsonl" % M["RUNS"]["warm-sft"]["demos"])
    assert cfg["output_dir"].startswith(M["VOLUME_MOUNT"] + "/")
    assert Path(cfg["output_dir"]).parent == Path(dataset).parent.parent == Path(M["WARM_MERGED_DIR"]).parent
    assert cfg["conversation_field"] == "prompt" and cfg["tools_field"] == "tools"
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|im_start|>assistant\n"
    assert cfg["use_peft"] is True and cfg["lora_r"] == 32 == rl["lora_r"]
    assert cfg["lora_target_modules"] == rl["lora_target_modules"]
    assert cfg["learning_rate"] == 1.0e-4  # agent-docs/optimization/peft.md, SFT LoRA start
    assert cfg["num_train_epochs"] == 2.0 and cfg["packing"] is False and cfg["max_length"] >= 1024
    steps = -(-400 // (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"])) * 2
    assert steps == 50
    assert cfg["save_strategy"] == "epoch" and cfg["report_to"] == "none" and cfg["eval_strategy"] == "no"


def test_the_documented_demos_command_writes_rows_the_sft_config_reads(tmp_path):
    run, cfg = M["RUNS"]["warm-sft"], load(SFT)
    out = tmp_path / "demos-400.jsonl"
    subprocess.run([sys.executable, "-m", "halo_shop", "demos", "--n", str(run["demos"]), "--seed", str(run["seed"]),
                    "--out", str(out), "--table"], cwd=ROOT, check=True, capture_output=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 400
    for r in rows:
        conv = json.loads(r[cfg["conversation_field"]])
        assert conv[-1]["role"] == "assistant"
        assert json.loads(r[cfg["tools_field"]])[0]["function"]["name"] == "fetch_url"


def test_pilot_warm_is_the_pilot_from_the_merged_model():
    a, b = load(PILOT), load(PILOT_WARM)
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == {"model_name_or_path", "model_name", "dataset", "output_dir"}
    assert b["model_name_or_path"] == b["model_name"] == M["WARM_MERGED_DIR"]
    assert b["dataset"] == ["/outputs/halo-shop-pilot-warm/data/train-160.jsonl"]
    assert b["output_dir"] == "/outputs/halo-shop-pilot-warm/checkpoints"
    assert b["max_steps"] == 20 and b["num_generations"] == 8
    per_step = b["per_device_train_batch_size"] * b["gradient_accumulation_steps"] // b["num_generations"]
    assert per_step * b["max_steps"] == M["RUNS"]["pilot-warm"]["rows"] == 160


def _functions():
    tree = ast.parse((ROOT / "modal_app.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", None) == "function":
                    out[node.name] = {k.arg: ast.unparse(k.value) for k in d.keywords}
    return out


def test_each_run_has_its_own_hard_limit_on_its_modal_function():
    f = _functions()
    # eval_heldout: tests/test_eval_modal.py; format_sft, eval_format (the control arm): tests/test_control_modal.py
    # eval_carryover (the carry-over test): tests/test_carryover_modal.py
    assert set(f) == {"train", "train_pilot_warm", "warm_sft", "eval_heldout", "format_sft", "eval_format",
                      "eval_carryover"}
    assert f["train"]["timeout"] == "TIMEOUT_SECONDS" and f["train"]["gpu"] == "GPU"
    assert f["train_pilot_warm"]["timeout"] == "PILOT_WARM_TIMEOUT_SECONDS" and f["train_pilot_warm"]["gpu"] == "GPU"
    assert f["warm_sft"]["timeout"] == "SFT_TIMEOUT_SECONDS" and f["warm_sft"]["gpu"] == "SFT_GPU"
    assert all(v["retries"] == "0" for v in f.values())
    assert M["TIMEOUT_SECONDS"] == 60 * 60 and M["PILOT_WARM_TIMEOUT_SECONDS"] == 20 * 60
    assert M["SFT_TIMEOUT_SECONDS"] == 25 * 60
    assert M["GPU"] == "H100:2" and M["SFT_GPU"] == "H100"
    assert M["SFT_MERGE_MARGIN_SECONDS"] < M["SFT_TIMEOUT_SECONDS"]
    src = (ROOT / "modal_app.py").read_text()
    # The SFT verdict line is printed as "HALO-SHOP %s: ..." % run.upper(), i.e. "HALO-SHOP WARM-SFT: ...".
    assert 'print("HALO-SHOP %s: %s | run=%s | stage=%s | steps=%s' in src and "run.upper(), result[\"verdict\"]" in src
    assert "warm-sft".upper() == "WARM-SFT" and "(1 GPU)" in src


def test_cost_caps_match_the_readme():
    def per_hour(gpus):
        return 3600 * (gpus * M["PRICE_H100_PER_S"] + M["CPU_CORES"] * M["PRICE_CPU_CORE_PER_S"]
                       + M["MEMORY_MIB"] / 1024 * M["PRICE_MEM_GIB_PER_S"])

    assert round(per_hour(1), 2) == 4.84 and round(per_hour(2), 2) == 8.79
    assert round(per_hour(1) * M["SFT_TIMEOUT_SECONDS"] / 3600, 2) == 2.02
    assert round(per_hour(2) * M["PILOT_WARM_TIMEOUT_SECONDS"] / 3600, 2) == 2.93
    readme = (ROOT / "README.md").read_text()
    for figure in ("$4.84", "$8.79", "$2.02", "$2.93"):
        assert figure in readme, figure


def test_new_files_hold_no_home_paths_or_keys():
    for p in [SFT, PILOT_WARM, ROOT / "halo_shop" / "demos.py", ROOT / "scripts" / "analyze_run.py",
              ROOT / "modal_app.py", ROOT / "README.md"]:
        text = p.read_text()
        assert "/Users/" not in text and "/home/" not in text, p
        if p.name != "README.md":  # the README shows the `modal secret create ... HF_TOKEN=<your token>` command
            assert "HF_TOKEN=" not in text and "WHITECIRCLE_API_KEY=" not in text, p


def test_halo_config_classes_accept_the_warm_yamls():
    """Halo's own parse (scripts/validate_configs_with_halo.py). The SFT parse also imports boto3 and the GRPO one
    trl/accelerate/ruamel.yaml; skipped when those are not importable."""
    for module in ("trl", "accelerate", "ruamel.yaml", "halo", "boto3"):
        pytest.importorskip(module, reason="%s not importable; run scripts/validate_configs_with_halo.py instead"
                            % module)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_configs_with_halo.py"), str(SFT),
                        str(PILOT_WARM)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert "OK %s (SFT)" % SFT in r.stdout and r.stdout.count("OK ") == 2
