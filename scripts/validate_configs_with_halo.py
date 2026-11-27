"""Parse a training YAML with Halo's own config classes, on a machine without a GPU (a Mac).

    python scripts/validate_configs_with_halo.py configs/smoke.yaml configs/train.yaml
    python scripts/validate_configs_with_halo.py configs/warm-sft.yaml       # an SFT config (no environment_type)

This is the same parse Halo's scripts/training/grpo/environmental.py does first: HaloArgumentParser over
EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, TRL's GRPOConfig, ModelArguments and
ParallelismArguments. It catches misspelled keys (refused, not ignored), wrong types and the per-class field checks.
It does NOT load a model, start Ray or talk to a vLLM server; those checks run only on the GPU machine.

Why it needs a stand-in for Triton: halo.configs.grpo_environmental imports halo.configs.grpo, which imports
halo.models.fp8_rollout -> halo.kernels.lowp.block_fp8 -> halo.kernels.lowp.quantization, whose line
``from triton.runtime.jit import JITFunction`` runs at import time. Triton (the GPU kernel compiler) has no macOS
wheel, so the import fails with ``ModuleNotFoundError: No module named 'triton'``. Nothing in the config classes
uses Triton, so this script installs an inert stand-in for the ``triton`` package AFTER importing ``halo`` (which
makes transformers see no Triton, as on a real Mac). Any actual kernel call would fail; none is made.

Needs, besides Halo installed with --no-deps (README): trl 1.14, accelerate 1.11 and ruamel.yaml 0.19
importable, e.g. on PYTHONPATH from ``uv pip install --target <dir> --no-deps ...``.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types


class _Inert:
    """Any attribute, call or index returns another inert object; used as a decorator it returns the function."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _Inert()

    def __getitem__(self, key):
        return _Inert()

    def __mro_entries__(self, bases):
        return (object,)


def _module_getattr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Inert()


class _TritonStandIn(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = _module_getattr
        module.__version__ = "0.0.0+inert-stand-in"
        return module

    def exec_module(self, module):
        pass


def _prepare_imports() -> None:
    import halo  # noqa: F401  first, so transformers records that Triton is absent

    try:
        import triton  # noqa: F401
    except ImportError:
        sys.meta_path.insert(0, _TritonStandIn())


def is_sft(path: str) -> bool:
    """An RL config names an environment; an SFT config (configs/warm-sft.yaml) does not."""
    import yaml

    with open(path) as f:
        return "environment_type" not in (yaml.safe_load(f) or {})


def parse_sft(path: str):
    """The parse Halo's scripts/training/sft.py does first (parse_script_args over SFTScriptArguments, TRL's
    SFTConfig, ModelArguments, ParallelismArguments). Returns (script_args, sft_config, model_args, parallelism)."""
    _prepare_imports()
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments

    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    return parser.parse_yaml_file(path)


def parse(path: str):
    """Return (script_args, env_config, async_config, grpo_config, model_args, parallelism_args)."""
    _prepare_imports()

    from trl import GRPOConfig

    from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments

    parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig,
                                 GRPOConfig, ModelArguments, ParallelismArguments))
    return parser.parse_yaml_file(path)


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    for path in paths:
        if is_sft(path):
            args, sft, model, _ = parse_sft(path)
            print("OK %s (SFT): dataset=%s conversation_field=%s tools_field=%s train_on_completions_only=%s "
                  "assistant_message_template=%r epochs=%s lr=%s max_length=%s use_peft=%s lora_r=%s output_dir=%s"
                  % (path, args.dataset, args.conversation_field, args.tools_field, args.train_on_completions_only,
                     args.assistant_message_template, sft.num_train_epochs, sft.learning_rate, sft.max_length,
                     model.use_peft, model.lora_r, sft.output_dir))
            continue
        args, env, rollout, grpo, model, _ = parse(path)
        print("OK %s: environment_type=%s env_config=%s dataset=%s max_steps=%s num_generations=%s "
              "rollout_max_tokens=%s use_peft=%s lora_r=%s output_dir=%s model=%s model_name=%s"
              % (path, env.environment_type, env.to_env_config(), args.dataset, grpo.max_steps, grpo.num_generations,
                 rollout.rollout_max_tokens, model.use_peft, model.lora_r, grpo.output_dir, model.model_name_or_path,
                 rollout.model_name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
