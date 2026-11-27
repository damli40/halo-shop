"""The two training YAMLs and the Modal launcher agree with each other and with the environment.

Runs without Modal, a GPU or Halo's GPU-only packages: modal_app.py is read as text (its constants are parsed with
``ast``, never imported, so no network call and no Modal login). The full parse through Halo's own config classes is
``scripts/validate_configs_with_halo.py``; the last test runs it when its extra packages are importable.
"""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"smoke": ROOT / "configs" / "smoke.yaml", "train": ROOT / "configs" / "train.yaml"}


def modal_constants() -> dict:
    """Top-level NAME = <literal> assignments of modal_app.py, evaluated without importing it."""
    tree = ast.parse((ROOT / "modal_app.py").read_text())
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.Mod, ast.Mult, ast.Add, ast.Tuple,
               ast.List, ast.Dict, ast.UnaryOp, ast.USub)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            expr = ast.Expression(node.value)
            # Only literals, names already read, % * + and str(): nothing else in the file runs.
            calls_ok = all(isinstance(n.func, ast.Name) and n.func.id == "str" for n in ast.walk(expr)
                           if isinstance(n, ast.Call))
            if calls_ok and all(isinstance(n, (*allowed, ast.Call)) for n in ast.walk(expr)):
                try:
                    out[node.targets[0].id] = eval(compile(expr, "modal_app.py", "eval"), {"__builtins__": {"str": str}},
                                                   out)
                except NameError:
                    pass
    return out


M = modal_constants()


def load(name):
    return yaml.safe_load(CONFIGS[name].read_text())


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_environment_and_reward_source(name):
    cfg = load(name)
    assert cfg["environment_type"] == "halo_shop"
    # Only the environment's own grade for now; the whitecircle term stays a comment until a key exists.
    assert cfg["rewards"] == [{"source": "environment"}]
    assert "whitecircle" in CONFIGS[name].read_text()  # the placeholder is there, commented out
    assert "WHITECIRCLE_API_KEY=" not in CONFIGS[name].read_text()


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_dataset_path_is_the_one_the_launcher_builds(name):
    cfg, run = load(name), M["RUNS"][name]
    assert M["RUNS"][name]["config"] == "configs/%s.yaml" % name
    (dataset,) = cfg["dataset"]
    assert dataset.startswith(M["VOLUME_MOUNT"] + "/"), "the dataset must live on the Modal volume"
    assert dataset.endswith("/train-%d.jsonl" % run["rows"]), "file name must match the rows modal_app.py builds"
    assert cfg["output_dir"].startswith(M["VOLUME_MOUNT"] + "/")
    assert Path(cfg["output_dir"]).parent == Path(dataset).parent.parent  # <run>/data and <run>/checkpoints
    assert cfg["context_fields"] == ["seed", "kind"] and cfg["prompt_field"] == "prompt"
    assert cfg["answer_field"] == "answer"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_halo_reads_the_dataset_path_as_a_local_jsonl_file(name):
    paths = pytest.importorskip("halo.data.sources.paths", reason="Halo is not installed; see README")
    (dataset,) = load(name)["dataset"]
    assert paths.parse_dataset_source(dataset) == ("local", None, dataset)
    assert paths.data_file_builder(dataset) == "json"


def test_the_documented_build_command_writes_rows_the_config_can_read(tmp_path):
    """Exactly the command modal_app.py runs (python -m halo_shop build ...), at the smoke size."""
    cfg, run = load("smoke"), M["RUNS"]["smoke"]
    out = tmp_path / Path(cfg["dataset"][0]).name
    subprocess.run([sys.executable, "-m", "halo_shop", "build", "--n", str(run["rows"]), "--seed", str(run["seed"]),
                    "--split", run["split"], "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == run["rows"]
    for r in rows:
        for column in [cfg["prompt_field"], cfg["answer_field"], *cfg["context_fields"]]:
            assert column in r
    # 4 prompts are trained on (2 steps x 2 prompts); the file must hold at least that many.
    per_step = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] // cfg["num_generations"]
    assert run["rows"] >= per_step * cfg["max_steps"]


def test_smoke_is_small_and_stops_by_itself():
    cfg = load("smoke")
    assert cfg["max_steps"] in (1, 2)
    assert cfg["use_peft"] is True and cfg["lora_r"] <= 32
    assert cfg["num_generations"] <= 4 and cfg["rollout_max_tokens"] <= 1024 and cfg["max_turns"] <= 4
    assert cfg["save_steps"] == cfg["max_steps"]  # the adapter is written at the last step
    assert cfg["report_to"] == "none"
    # Halo's rule (objective.md): per-device batch x accumulation must divide by num_generations.
    assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0
    assert M["TIMEOUT_SECONDS"] == 60 * 60 and M["GPU"] == "H100:2"
    assert 'timeout=TIMEOUT_SECONDS' in (ROOT / "modal_app.py").read_text()


def test_train_draft_is_marked_untested():
    text = CONFIGS["train"].read_text()
    assert "UNTESTED" in text.splitlines()[0]
    cfg = load("train")
    assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0


def test_launcher_uses_the_pinned_release_images():
    assert M["TRAIN_IMAGE"] == "public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2"
    assert M["VLLM_IMAGE"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0rc2"
    args = M["VLLM_ARGS"]
    assert args[args.index("--tool-call-parser") + 1] == "hermes"
    for flag in ("--return-tokens-as-token-ids", "--enable-auto-tool-choice", "--enable-prefix-caching"):
        assert flag in args
    assert args[args.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert "--reasoning-parser" not in args and "--chat-template" not in args


def test_committed_files_hold_no_home_paths_or_keys():
    for path in [ROOT / "modal_app.py", *CONFIGS.values(), ROOT / "scripts" / "patch_halo_registry.py",
                 ROOT / "scripts" / "validate_configs_with_halo.py"]:
        text = path.read_text()
        assert "/Users/" not in text and "/home/" not in text, path
        for marker in ("hf_", "wc-", "sk-", "MODAL_TOKEN"):
            assert marker + "x" not in text  # cheap guard; the real rule is: secrets come from Modal secrets only
        assert "HF_TOKEN=" not in text, path


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_yaml_env_settings_build_the_environment(name):
    """The dict EnvironmentConfig.to_env_config() would give (rewards -> reward_terms, max_turns) builds the env."""
    pytest.importorskip("halo.environments.protocols.native_tool_use", reason="Halo is not installed; see README")
    from halo.environments.registry import _environment_registry, build_environment

    from halo_shop.env import ENV_NAME, ShopEnvironment, register

    cfg = load(name)
    before = dict(_environment_registry)
    try:
        register(override=True)
        env = build_environment(ENV_NAME, {"reward_terms": cfg["rewards"], "max_turns": cfg["max_turns"]})
        assert isinstance(env, ShopEnvironment) and env.max_turns == cfg["max_turns"]
    finally:
        _environment_registry.clear()
        _environment_registry.update(before)


def test_registry_patch_registers_halo_shop_in_a_fresh_process(tmp_path):
    """scripts/patch_halo_registry.py on a copy of the installed Halo: a new interpreter (as a Ray worker is) that
    imports the registry finds halo_shop. Twice is a no-op; a file that is not Halo's registry is refused."""
    registry_mod = pytest.importorskip("halo.environments.registry", reason="Halo is not installed; see README")
    import halo

    copy = tmp_path / "halo"
    shutil.copytree(Path(halo.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    target = copy / "environments" / "registry.py"
    patcher = [sys.executable, str(ROOT / "scripts" / "patch_halo_registry.py"), str(target)]
    assert "patched" in subprocess.run(patcher, check=True, capture_output=True, text=True).stdout
    assert "already" in subprocess.run(patcher, check=True, capture_output=True, text=True).stdout
    assert target.read_text().count("_halo_shop_register()") == 1

    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    probe = ("import halo, halo.environments.registry as r; assert halo.__file__.startswith(%r), halo.__file__; "
             "print(sorted(r.get_registered_environments())); "
             "e = r.build_environment('halo_shop', {'reward_terms': [{'source': 'environment'}], 'max_turns': 4}); "
             "print(type(e).__name__, e.max_turns)" % str(copy))
    r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "'halo_shop'" in r.stdout and "ShopEnvironment 4" in r.stdout
    assert "'react_math'" in r.stdout  # the built-ins are still there

    bad = tmp_path / "not_registry.py"
    bad.write_text("x = 1\n")
    r = subprocess.run(patcher[:2] + [str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "does not look like" in (r.stdout + r.stderr)
    assert registry_mod  # the real installed registry was never touched
    assert "_halo_shop_register" not in Path(registry_mod.__file__).read_text()


def test_halo_config_classes_accept_both_yamls():
    """The same parse Halo's training script does. Needs trl/accelerate/ruamel.yaml importable
    (see scripts/validate_configs_with_halo.py); skipped otherwise."""
    for module in ("trl", "accelerate", "ruamel.yaml", "halo"):
        pytest.importorskip(module, reason="%s not importable; run scripts/validate_configs_with_halo.py instead"
                            % module)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_configs_with_halo.py"),
                        *map(str, CONFIGS.values())], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert r.stdout.count("OK ") == 2
