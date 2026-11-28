"""Run a halo-shop job on Modal. RL runs: one container, 2 GPUs, a hard 60-minute limit (20 for pilot-warm).

    modal run modal_app.py                  # the smoke test (configs/smoke.yaml): 2 training updates, then stop
    modal run modal_app.py --config train   # the full-run draft (configs/train.yaml), UNTESTED
    modal run modal_app.py --config warm-sft     # WARM START 1/2: SFT on 400 worked examples, ONE H100, hard 25 min
    modal run modal_app.py --config pilot-warm   # WARM START 2/2: the pilot from the merged SFT model, hard 20 min
    modal run modal_app.py --config eval-heldout # HELD-OUT TEST: base vs warm, no training, ONE H100, hard 25 min
    modal run modal_app.py --config eval-heldout --extra-models /outputs/<folder>   # ... plus more model folders
    modal run modal_app.py --config format-sft   # CONTROL ARM 1/2: SFT on 400 claim-free examples, ONE H100, hard 12 min
    modal run modal_app.py --config eval-format  # CONTROL ARM 2/2: held-out test of that model only, ONE H100, hard 15 min
    modal run modal_app.py --config eval-carryover  # CARRY-OVER TEST: warm, control, base; ONE H100, hard 30 min

The carry-over test (evidence/PLAN-carryover.md): eval-heldout's function logic (`_eval_run`) on all three models
(warm, control, base, in that order) and the carry-over evalset (`python -m halo_shop evalset-carryover --seed 12`;
600 cases, one try each, case ids pinned), reported by scripts/analyze_carryover.py. It refuses to start, locally
and again in the container before any model is downloaded or served, unless BOTH merged models (warm-sft's and
format-sft's) are on the volume. Final line "HALO-SHOP EVAL-CARRYOVER:".

The control arm (README "Control arm"): format-sft is warm-sft's function logic (`_sft_run`) on the control examples
(`python -m halo_shop demos --set format`), saving to /outputs/halo-shop-format/merged with its own marker file;
eval-format is eval-heldout's function logic (`_eval_run`) on that one model, labelled `format`, with the same evalset
(the builder seed and the case ids are checked against eval-heldout's). Final lines "HALO-SHOP FORMAT-SFT:" and
"HALO-SHOP EVAL-FORMAT:".

The eval-heldout run (function `eval_heldout`, at the end) builds the evalset (`python -m halo_shop evalset`), then for
each model in turn starts vLLM on GPU 0, scores it with `python -m halo_shop eval` (Halo's own episode loop, no
trainer), and stops vLLM: first the base model, then the warm-start folder, then any --extra-models folders (or the
comma-separated list in the HALO_SHOP_EVAL_EXTRA_MODELS environment variable). It prints ONE final line starting
"HALO-SHOP EVAL-HELDOUT:". See README "Held-out test".

The warm-sft run (function `warm_sft`, below the RL function) builds the examples (`python -m halo_shop demos`), runs
Halo's scripts/training/sft.py on GPU 0, merges the last adapter into the base model with
scripts/after_training/merge_peft_adapters.py, saves the merged model to /outputs/halo-shop-warm/merged with a marker
file written last, and prints ONE final line starting "HALO-SHOP WARM-SFT:". pilot-warm refuses to start (before any
GPU is asked for, and again inside the container) unless that marker exists.

What happens inside the container, in order (each step logs a "[halo-shop] STAGE <name>" line):
  1. checks: 2 H100-class GPUs are visible, both Python stacks load and can use the GPU;
  2. builds the dataset with `python -m halo_shop build`, at the path the YAML names;
  3. downloads the model once into a cache volume (about 8 GB; later runs reuse it);
  4. starts Halo's patched vLLM 0.32.0 server on GPU 1 and waits for /health;
  5. runs Halo's trainer on GPU 0: torchrun scripts/training/grpo/environmental.py <yaml>;
  6. checks the checkpoint and saved episodes, then prints ONE final line starting "HALO-SHOP SMOKE:".

Why two Python stacks in one container: Halo publishes the trainer and the vLLM server as separate images because
their torch/transformers versions conflict (vendor/halo/Dockerfile, first lines). The weight push from trainer to
server goes over NCCL, which needs both on one machine here. So the image starts from Halo's trainer image and
copies the vLLM image's whole Python package folder into /opt/vllm-site, run from its own virtual environment
(/opt/vllm-venv) so the two never see each other's packages.

No secrets live in this file. The model is public; a Hugging Face token is optional (README "Smoke test").
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import modal
from modal.exception import FunctionTimeoutError

# ---- Fixed choices (the pytest in tests/test_configs.py reads these names) -------------------------------------
APP_NAME = "halo-shop"
HALO_RELEASE = "1.3.0rc2"                      # = vendor/halo, commit 9f32a5f; the image labels say revision 9f32a5f70
VLLM_VERSION = "0.32.0"
REGISTRY = "public.ecr.aws"
REPOSITORY = "whitecircle/halo"
TRAIN_IMAGE = "%s/%s:hopper-%s" % (REGISTRY, REPOSITORY, HALO_RELEASE)
VLLM_IMAGE = "%s/%s:vllm-%s-%s" % (REGISTRY, REPOSITORY, VLLM_VERSION, HALO_RELEASE)
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GPU = "H100:2"
TIMEOUT_SECONDS = 60 * 60                      # HARD limit: Modal kills the container at 60 minutes
SFT_GPU = "H100"                               # warm-sft: ONE H100 (SFT needs no vLLM server)
SFT_TIMEOUT_SECONDS = 25 * 60                  # HARD limit of the warm-sft function
PILOT_WARM_TIMEOUT_SECONDS = 20 * 60           # HARD limit of the pilot-warm function (the plain pilot took 10.4 min)
EVAL_GPU = "H100"                              # eval-heldout: ONE H100 (vLLM only; no trainer)
EVAL_TIMEOUT_SECONDS = 25 * 60                 # HARD limit of the eval-heldout function
EVAL_STOP_MARGIN_SECONDS = 2 * 60              # eval: start no episode this long before the hard limit (write, commit)
EVAL_VLLM_RESERVE_SECONDS = 6 * 60             # eval: time kept for each LATER model's vLLM start (pilots: 169-262 s)
EVAL_HELDOUT_RESERVE_SECONDS = 4 * 60          # eval: time kept for each later model's held-out cases (until measured)
EVAL_LOST_LIMIT = 0.05                         # eval: FAIL if more than this share of a model's held-out episodes is lost
EVAL_DIR = "/outputs/halo-shop-eval"           # eval: <EVAL_DIR>/<run id>/{evalset.jsonl, episodes.jsonl, report.md}
EVAL_EXTRA_MODELS_ENV = "HALO_SHOP_EVAL_EXTRA_MODELS"  # eval: comma-separated extra model folders on the volume
SFT_MERGE_MARGIN_SECONDS = 8 * 60              # warm-sft: stop SFT this long before the hard limit, to merge and save
FORMAT_SFT_TIMEOUT_SECONDS = 12 * 60           # HARD limit of the format-sft function (warm-sft took 2.9 min in all)
FORMAT_SFT_MERGE_MARGIN_SECONDS = 5 * 60       # format-sft: SFT must end by minute 7, leaving 5 min to merge and save
EVAL_FORMAT_TIMEOUT_SECONDS = 15 * 60          # HARD limit of the eval-format function (eval-heldout: 2 models, 7.9 min)
EVAL_CARRYOVER_TIMEOUT_SECONDS = 30 * 60       # HARD limit of the eval-carryover function (3 models x 600 episodes)
# sha256 of eval-heldout's 400 case ids, one per line in file order (evidence/eval-heldout-20261128-014417/evalset.jsonl).
# eval-format refuses to score if its evalset's ids differ (tests/test_control_modal.py recomputes it from that file).
HELDOUT_EVALSET_IDS_SHA256 = "b3401ac95d1a056d4c1cdc9e62e7010ad8d6462d110216a0fb55965f704dcf1e"
# sha256 of the carry-over evalset's 600 case ids (python -m halo_shop evalset-carryover --seed 12), one per line in
# file order. eval-carryover refuses to score if the container builds different cases (tests/test_carryover_modal.py
# recomputes it).
CARRYOVER_EVALSET_IDS_SHA256 = "0cb119a4a67c2a3a52cbda3526f62e4d762101bac912bdce36189199e0d06ff2"
TRAIN_DEADLINE_MARGIN_SECONDS = 4 * 60         # stop training this long before the hard limit, to log and save
GPU_WAIT_MINUTES = 15                          # give up (cancel, nothing billed) if no GPUs start within this
VLLM_START_TIMEOUT_SECONDS = 15 * 60
CPU_CORES = 8.0
MEMORY_MIB = 64 * 1024
VOLUME_NAME = "halo-shop-outputs"
VOLUME_MOUNT = "/outputs"
HF_CACHE_VOLUME_NAME = "halo-shop-hf-cache"
HF_CACHE_MOUNT = "/hf-cache"
STATUS_DICT_NAME = "halo-shop-run-status"
HF_SECRET_ENV = "HALO_SHOP_HF_SECRET"         # optional: name of a Modal secret holding HF_TOKEN

# Prices read from modal.com/pricing on 2026-11-27 (USD per second). Used only for the estimate in the final line.
PRICE_H100_PER_S = 0.001097
PRICE_CPU_CORE_PER_S = 0.0000131
PRICE_MEM_GIB_PER_S = 0.00000222

# Which YAML and which dataset build each run uses. An RL YAML's `dataset:` path must end in train-<rows>.jsonl.
# Every RL dataset here must also be listed in halo_shop.demos.RL_DATASETS (tests/test_demos.py checks it), so the
# worked examples never contain an RL prompt.
RUNS = {
    "smoke": {"config": "configs/smoke.yaml", "rows": 16, "seed": 1, "split": "train"},
    "train": {"config": "configs/train.yaml", "rows": 2000, "seed": 1, "split": "train"},
    "pilot": {"config": "configs/pilot.yaml", "rows": 160, "seed": 1, "split": "train"},
    "pilot-hint": {"config": "configs/pilot-hint.yaml", "rows": 160, "seed": 1, "split": "train"},
    "pilot-warm": {"config": "configs/pilot-warm.yaml", "rows": 160, "seed": 1, "split": "train", "warm": True},
    # SFT, not RL: `demos` worked examples from `python -m halo_shop demos --seed <seed>`; the YAML's dataset path must
    # end in demos-<demos>.jsonl.
    "warm-sft": {"config": "configs/warm-sft.yaml", "demos": 400, "seed": 7, "sft": True},
    # No training and no YAML: the held-out test (python -m halo_shop evalset --seed <seed>; 2 tries per case, 16 at a
    # time). Its scenario seeds are disjoint from every dataset above (tests/test_evalset.py).
    "eval-heldout": {"eval": True, "seed": 11, "tries": 2, "concurrency": 16},
    # CONTROL ARM. SFT on the claim-free examples (`python -m halo_shop demos --set format --seed 17`); same YAML fields
    # as warm-sft except the data and output folders.
    "format-sft": {"config": "configs/format-sft.yaml", "demos": 400, "seed": 17, "sft": True, "set": "format"},
    # The held-out test of the control model ONLY: the same evalset seed, tries and concurrency as eval-heldout.
    "eval-format": {"eval": True, "seed": 11, "tries": 2, "concurrency": 16, "only": "format",
                    "evalset_ids_sha256": HELDOUT_EVALSET_IDS_SHA256},
    # CARRY-OVER TEST (evidence/PLAN-carryover.md). Evaluation only: warm, control and base on the same 600 cases in the
    # same order, one try each (the reading rule counts per 100 cases), the same sampling and system prompt as
    # eval-heldout. "carryover" cases are never cut for time; "anchor" cases (fresh list kinds) are cut first. Both
    # merged models must exist or nothing runs.
    "eval-carryover": {"eval": True, "seed": 12, "tries": 1, "concurrency": 16, "evalset": "evalset-carryover",
                       "report": "analyze_carryover.py", "primary_part": "carryover", "cut_part": "anchor",
                       "require_all_models": True, "evalset_ids_sha256": CARRYOVER_EVALSET_IDS_SHA256,
                       # The reading uses warm and the control only; base runs last and no time is kept for it.
                       "unreserved": ("base",)},
}
# Where warm-sft saves the merged model, and the file it writes there LAST (so its presence means the save finished).
WARM_MERGED_DIR = "/outputs/halo-shop-warm/merged"
WARM_MARKER = "halo-shop-warm-sft.json"
# The same for format-sft (the control arm). Its own folder and marker, so it can never replace the warm model.
FORMAT_MERGED_DIR = "/outputs/halo-shop-format/merged"
FORMAT_MARKER = "halo-shop-format-sft.json"

# Paths inside the image.
WORKSPACE = "/workspace"                       # Halo's source tree in the trainer image (on its PYTHONPATH)
CONFIG_DIR = "/workspace/halo-shop-configs"
VLLM_SITE = "/opt/vllm-site"
VLLM_VENV = "/opt/vllm-venv"
VLLM_PY = VLLM_VENV + "/bin/python"
VLLM_CLI = "/opt/vllm-bin/vllm"
TRAINER_GPU = "0"
VLLM_GPU = "1"
VLLM_PORT = 8000

# The vLLM server flags. These are exactly the ones Halo's own launch files pass (vendor/halo/docker-compose.vllm.yml
# `command:`, and the Qwen3-4B-Instruct-2507 `docker run` line in agent-docs/infrastructure/rollout-servers.md,
# "Running it"), minus the ones that are empty by default there.
VLLM_ARGS = [
    MODEL,  # replaced at run time by the YAML's model_name_or_path (the same id for every run but pilot-warm)
    "--port", str(VLLM_PORT),
    "--tensor-parallel-size", "1",
    "--gpu-memory-utilization", "0.85",
    "--dtype", "auto",
    "--weight-transfer-config", '{"backend": "nccl"}',  # lets the trainer push new weights over NCCL
    "--moe-backend", "triton",                          # only matters for MoE models; Halo passes it always
    "--return-tokens-as-token-ids",                     # train_on_sampled_tokens reads the sampled ids from this
    "--logprobs-mode", "processed_logprobs",            # log-probs after temperature, which the trainer divides by
    "--enable-prefix-caching",                          # each turn re-sends the whole episode; this reuses it
    "--enable-auto-tool-choice",
    "--tool-call-parser", "hermes",                     # Qwen3 incl. the 2507 releases: JSON inside <tool_call> tags
    # Deliberately NOT passed: --reasoning-parser (this checkpoint does not think; Halo found vLLM 0.32's qwen3
    # parser turns its plain answers into "reasoning" and empties the turn), --chat-template (both sides use the
    # checkpoint's own), --max-model-len (Halo leaves it at the model's native window and probes it at startup).
]
VLLM_ENV = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",           # the image's own value (vendor/halo/Dockerfile.vllm)
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",   # no grammar-forced tool calls: rollouts stay the policy's own
    "VLLM_SERVER_DEV_MODE": "1",               # exposes the weight-transfer routes the trainer calls
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",  # Halo's vLLM patches load from here (sitecustomize)
    "VLLM_NCCL_SO_PATH": VLLM_SITE + "/nvidia/nccl/lib/libnccl.so.2",
}
# Same-machine NCCL recipe from docker-compose.vllm.yml, applied to both processes.
NCCL_ENV = {
    "NCCL_DEBUG": "WARN",
    "NCCL_IB_DISABLE": "1",
    "NCCL_NET": "Socket",
    "NCCL_P2P_LEVEL": "NVL",
    "NCCL_SOCKET_IFNAME": "^docker,veth",
}


# ---- Fail fast, locally, if an image cannot be pulled (anonymous registry check, no login) -----------------------
def _registry_has(image: str, timeout: float = 15.0) -> str | None:
    """None if the registry lists the image tag, else a plain reason."""
    repo_tag = image.split("/", 1)[1]
    repo, tag = repo_tag.rsplit(":", 1)
    try:
        with urllib.request.urlopen(
                "https://%s/token/?scope=repository:%s:pull" % (REGISTRY, repo), timeout=timeout) as r:
            token = json.load(r)["token"]
        req = urllib.request.Request(
            "https://%s/v2/%s/manifests/%s" % (REGISTRY, repo, tag), method="HEAD",
            headers={"Authorization": "Bearer " + token,
                     "Accept": "application/vnd.docker.distribution.manifest.v2+json, "
                               "application/vnd.oci.image.manifest.v1+json, "
                               "application/vnd.oci.image.index.v1+json"})
        with urllib.request.urlopen(req, timeout=timeout):
            return None
    except urllib.error.HTTPError as e:
        return "the registry answered HTTP %d for %s" % (e.code, image)
    except Exception as e:  # network down, DNS, timeout
        return "could not reach %s to check %s (%s)" % (REGISTRY, image, e)


if modal.is_local() and os.environ.get("HALO_SHOP_SKIP_IMAGE_CHECK") != "1":
    for _image in (TRAIN_IMAGE, VLLM_IMAGE):
        _why = _registry_has(_image)
        if _why:
            raise SystemExit("halo-shop: STOPPED before starting anything on Modal: %s. Nothing was billed. "
                             "(Set HALO_SHOP_SKIP_IMAGE_CHECK=1 to skip this check.)" % _why)


# ---- The image -------------------------------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_IGNORE = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    # Copy the vLLM image's Python packages (vLLM, its torch, its CUDA libraries) and Halo's vLLM patches. The vLLM
    # image keeps them in /usr/local/lib/python3.12/dist-packages (its VLLM_NCCL_SO_PATH points there).
    .dockerfile_commands([
        "COPY --from=%s /usr/local/lib/python3.12/dist-packages %s" % (VLLM_IMAGE, VLLM_SITE),
        "COPY --from=%s /opt/vllm_patches /opt/vllm_patches" % VLLM_IMAGE,
        "COPY --from=%s /opt/nccl_compat /opt/nccl_compat" % VLLM_IMAGE,
        "COPY --from=%s /usr/local/bin/vllm %s" % (VLLM_IMAGE, VLLM_CLI),  # the `vllm` command (a small script)
    ])
    # A virtual environment that sees ONLY the copied packages (no system site-packages), so vLLM never imports the
    # trainer's torch. addsitedir also runs the .pth files inside the copied folder.
    .run_commands(
        "python3 -m venv --without-pip %s || uv venv --python /usr/bin/python3 %s" % (VLLM_VENV, VLLM_VENV),
        "echo 'import site; site.addsitedir(\"%s\")' > %s/lib/python3.12/site-packages/zz_vllm_site.pth"
        % (VLLM_SITE, VLLM_VENV),
        "env -u LD_LIBRARY_PATH PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat %s -c \"import vllm, torch; "
        "assert vllm.__version__ == '%s', vllm.__version__; assert torch.__file__.startswith('%s'), torch.__file__; "
        "print('vllm', vllm.__version__, 'torch', torch.__version__)\"" % (VLLM_PY, VLLM_VERSION, VLLM_SITE),
    )
    # halo-shop: the package goes next to Halo's own source in /workspace, which is on PYTHONPATH for the trainer,
    # torchrun's workers and every Ray worker. It needs only the standard library.
    .add_local_dir(_HERE / "halo_shop", WORKSPACE + "/halo_shop", copy=True, ignore=_IGNORE)
    .add_local_dir(_HERE / "configs", CONFIG_DIR, copy=True, ignore=_IGNORE)
    .add_local_file(_HERE / "scripts" / "patch_halo_registry.py", "/opt/halo-shop/patch_halo_registry.py", copy=True)
    .add_local_file(_HERE / "scripts" / "analyze_eval.py", "/opt/halo-shop/analyze_eval.py", copy=True)
    .add_local_file(_HERE / "scripts" / "analyze_carryover.py", "/opt/halo-shop/analyze_carryover.py", copy=True)
    .run_commands(
        "python /opt/halo-shop/patch_halo_registry.py %s/halo/environments/registry.py" % WORKSPACE,
        # The trainer, torchrun and Ray workers run with PYTHONPATH=/workspace; prove that resolves to the patched copy.
        "cd / && PYTHONPATH=%s python -c \"import halo, halo.environments.registry as r; "
        "assert r.__file__.startswith('%s/halo/'), r.__file__; "
        "assert 'halo_shop' in r.get_registered_environments(), r.get_registered_environments(); "
        "print('registered:', r.get_registered_environments())\"" % (WORKSPACE, WORKSPACE),
    )
)

app = modal.App(APP_NAME)
outputs = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
_secrets = [modal.Secret.from_name(os.environ[HF_SECRET_ENV])] if os.environ.get(HF_SECRET_ENV) else []


# ---- Helpers that run inside the container ---------------------------------------------------------------------
class Stop(Exception):
    """A planned stop with a plain-language reason; `stage` says how far the run got."""

    def __init__(self, stage: str, reason: str):
        super().__init__(reason)
        self.stage, self.reason = stage, reason


def say(msg: str) -> None:
    print("[halo-shop] " + msg, flush=True)


class Proc:
    """A child process whose output is printed with a prefix, saved to a file, and kept (last lines) for errors."""

    def __init__(self, name: str, cmd: list[str], env: dict, cwd: str, log_path: Path):
        self.name, self.tail = name, deque(maxlen=60)
        self.matched: set[str] = set()
        self._log = open(log_path, "a", buffering=1)
        self.p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, start_new_session=True)
        self._t = threading.Thread(target=self._pump, daemon=True)
        self._t.start()

    def _pump(self):
        for line in self.p.stdout:
            line = line.rstrip("\n")
            self.tail.append(line)
            self._log.write(line + "\n")
            print("[%s] %s" % (self.name, line), flush=True)
            for needle in WATCH_FOR:
                if needle in line:
                    self.matched.add(needle)

    def stop(self, grace: float = 20.0):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, 15)
                self.p.wait(grace)
            except Exception:
                try:
                    os.killpg(self.p.pid, 9)
                except Exception:
                    pass
        self._t.join(5)
        self._log.close()

    def last(self, n: int = 25) -> str:
        return "\n".join(list(self.tail)[-n:])


# Log lines worth knowing about (Halo's own wording; see the README failure list).
DONE_LINE = "training completed successfully!"
WATCH_FOR = (DONE_LINE, "Unknown environment type", "tool parser", "CUDA out of memory", "NCCL error")


def run_checked(cmd: list[str], env: dict, stage: str, what: str, cwd: str = WORKSPACE, timeout: int = 900) -> str:
    try:
        r = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Stop(stage, "%s took longer than %d s" % (what, timeout))
    if r.returncode != 0:
        raise Stop(stage, "%s failed (exit %d): %s" % (what, r.returncode, (r.stdout + r.stderr)[-1500:]))
    return r.stdout


def trainer_env(base: dict, ld_path: str) -> dict:
    env = dict(base)
    env.update(NCCL_ENV)
    # PYTHONPATH pinned to the image's own value, so nothing the Modal runtime adds reaches the trainer or Ray.
    env.update({"CUDA_VISIBLE_DEVICES": TRAINER_GPU, "LD_LIBRARY_PATH": ld_path, "HF_HOME": HF_CACHE_MOUNT,
                "PYTHONPATH": WORKSPACE,
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"})
    return env


def vllm_env(base: dict, ld_path: str, gpu: str = VLLM_GPU) -> dict:
    env = dict(base)
    env.update(NCCL_ENV)
    env.update(VLLM_ENV)
    # Drop the trainer's torch/TensorRT library folders: vLLM must load its own torch's libraries.
    ld = ":".join(p for p in ld_path.split(":") if p and "dist-packages" not in p)
    env.update({"CUDA_VISIBLE_DEVICES": gpu, "LD_LIBRARY_PATH": ld, "HF_HOME": HF_CACHE_MOUNT,
                "PATH": VLLM_VENV + "/bin:" + env.get("PATH", "")})
    env.pop("PYTHONHOME", None)
    return env


CUDA_PROBE = ("import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; "
              "x = torch.ones(1024, device='cuda'); assert float(x.sum()) == 1024.0; "
              "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))")


def pick_library_path(base: dict, with_vllm: bool = True, vllm_gpu: str = VLLM_GPU) -> str:
    """The trainer image puts CUDA's forward-compatibility libraries on LD_LIBRARY_PATH; NVIDIA's entrypoint
    normally removes them when the machine's driver is new enough. Try as-is, then without them."""
    ld = base.get("LD_LIBRARY_PATH", "")
    without_compat = ":".join(p for p in ld.split(":") if p and "cuda/compat" not in p)
    errors = []
    for candidate in (ld, without_compat):
        ok = True
        stacks = (("trainer", "python", trainer_env), ("vLLM", VLLM_PY, lambda b, ld: vllm_env(b, ld, vllm_gpu)))
        for name, py, env_fn in (stacks if with_vllm else stacks[:1]):
            r = subprocess.run([py, "-c", CUDA_PROBE], env=env_fn(base, candidate), capture_output=True, text=True,
                               timeout=300)
            if r.returncode != 0:
                ok = False
                errors.append("%s stack: %s" % (name, (r.stdout + r.stderr).strip()[-600:]))
                break
            say("CUDA ok in the %s stack: %s" % (name, r.stdout.strip()))
        if ok:
            return candidate
    raise Stop("cuda_probe", "a GPU is visible but CUDA does not work in the image on this machine's driver. "
                             + " | ".join(errors))


def check_gpus(count: int = 2) -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        raise Stop("gpu_check", "nvidia-smi did not run (%s): no GPU in this container" % e)
    gpus = [g for g in out.splitlines() if g.strip()]
    if len(gpus) < count or not all(("H100" in g or "H200" in g) for g in gpus):
        raise Stop("gpu_check", "expected %d H100 GPU(s), got: %s" % (count, out or "none"))
    return out


def check_image() -> None:
    missing = [p for p in (WORKSPACE + "/halo", WORKSPACE + "/scripts/training/grpo/environmental.py",
                           WORKSPACE + "/halo_shop", VLLM_PY, VLLM_CLI, VLLM_SITE + "/vllm", "/opt/vllm_patches/sitecustomize.py")
               if not os.path.exists(p)]
    if missing:
        raise Stop("image_check", "the image is not the one this script builds; missing: %s" % missing)


def read_yaml(path: str) -> dict:
    import yaml  # PyYAML ships in the trainer image (transformers needs it)

    with open(path) as f:
        return yaml.safe_load(f)


def wait_for_health(proc: Proc, deadline: float) -> None:
    url = "http://127.0.0.1:%d/health" % VLLM_PORT
    while time.time() < deadline:
        if proc.p.poll() is not None:
            raise Stop("vllm_start", "the vLLM server exited (code %s) before it was ready. Last lines:\n%s"
                       % (proc.p.returncode, proc.last()))
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise Stop("vllm_start", "the vLLM server was not healthy after %d s" % VLLM_START_TIMEOUT_SECONDS)


def summarize_episodes(output_dir: str) -> dict:
    """Read Halo's saved episodes (<output_dir>/completions/completions_<step>/rank<NN>.parquet)."""
    import pyarrow.parquet as pq  # in the trainer image (datasets needs it)

    files = sorted(Path(output_dir, "completions").glob("completions_*/*.parquet"))
    rewards, with_tool = [], 0
    for f in files:
        table = pq.read_table(f).to_pydict()
        texts = table.get("completion", [])
        rewards += [float(r) for r in table.get("environment_reward", []) if r is not None]
        with_tool += sum(1 for t in texts if "fetch_url" in str(t))
    return {"parquet_files": len(files), "episodes": len(rewards), "with_fetch_url": with_tool,
            "mean_reward": round(sum(rewards) / len(rewards), 3) if rewards else None}


def estimate_cost(seconds: float, gpus: int = 2) -> float:
    per_s = gpus * PRICE_H100_PER_S + CPU_CORES * PRICE_CPU_CORE_PER_S + (MEMORY_MIB / 1024) * PRICE_MEM_GIB_PER_S
    return round(seconds * per_s, 2)


def merged_model_problem(merged_dir: str, marker: str, what: str, run_name: str) -> str | None:
    """None if an SFT run's merged model is complete on the (mounted) volume, else a plain reason."""
    d = Path(merged_dir)
    if not (d / marker).exists():
        return ("the %s model is missing: %s has no %s. Run `modal run modal_app.py --config %s` first "
                "and wait for 'HALO-SHOP %s: PASS'." % (what, merged_dir, marker, run_name, run_name.upper()))
    missing = [n for n in ("config.json", "tokenizer_config.json") if not (d / n).exists()]
    if missing or not list(d.glob("*.safetensors")):
        return "the %s folder %s is incomplete (missing %s)" % (what, merged_dir, missing or "*.safetensors")
    return None


def warm_model_problem(merged_dir: str = WARM_MERGED_DIR) -> str | None:
    """None if warm-sft's merged model is complete on the (mounted) volume, else a plain reason."""
    return merged_model_problem(merged_dir, WARM_MARKER, "warm-start", "warm-sft")


def format_model_problem(merged_dir: str = FORMAT_MERGED_DIR) -> str | None:
    """None if format-sft's merged model (the control arm) is complete on the (mounted) volume, else a plain reason."""
    return merged_model_problem(merged_dir, FORMAT_MARKER, "control (format-sft)", "format-sft")


# eval-carryover's models, in the order they are served (labels as analyze_carryover.py reads them).
# Warm and the control first: the reading uses only them, so base (served last) cannot take their time.
CARRYOVER_MODELS = [("warm", WARM_MERGED_DIR), ("format", FORMAT_MERGED_DIR), ("base", MODEL)]

# Per SFT run: (merged folder, marker file, problem check). Each run writes only its own folder.
SFT_TARGETS = {
    "warm-sft": (WARM_MERGED_DIR, WARM_MARKER, warm_model_problem),
    "format-sft": (FORMAT_MERGED_DIR, FORMAT_MARKER, format_model_problem),
}


# ---- The GPU functions -----------------------------------------------------------------------------------------
# Each run's hard limit is set on its own Modal function, so Modal itself kills the container at that limit.
@app.function(image=image, gpu=GPU, timeout=TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES, memory=MEMORY_MIB,
              volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def train(run: str, run_id: str) -> dict:
    return _rl_run(run, run_id, TIMEOUT_SECONDS)


@app.function(image=image, gpu=GPU, timeout=PILOT_WARM_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES, memory=MEMORY_MIB,
              volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def train_pilot_warm(run: str, run_id: str) -> dict:
    return _rl_run(run, run_id, PILOT_WARM_TIMEOUT_SECONDS)


def _rl_run(run: str, run_id: str, timeout_s: int) -> dict:
    t0 = time.time()
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "running"
    spec = RUNS[run]
    stage = "start"
    procs: list[Proc] = []
    result = {"run": run, "run_id": run_id, "verdict": "FAIL", "stage": stage}
    run_dir = None
    try:
        if spec.get("warm"):
            stage = "warm_model_check"
            why = warm_model_problem()
            if why:
                raise Stop(stage, why)
            say("warm-start model found at %s" % WARM_MERGED_DIR)
        stage = "gpu_check"
        say("STAGE gpu_check")
        say("GPUs: " + check_gpus().replace("\n", " | "))
        stage = "image_check"
        check_image()
        base = dict(os.environ)
        stage = "cuda_probe"
        say("STAGE cuda_probe (both Python stacks)")
        ld_path = pick_library_path(base)

        stage = "config"
        cfg_path = "%s/%s" % (CONFIG_DIR, Path(spec["config"]).name)
        cfg = read_yaml(cfg_path)
        dataset, output_dir = cfg["dataset"][0], cfg["output_dir"]
        if not dataset.endswith("train-%d.jsonl" % spec["rows"]) or not dataset.startswith(VOLUME_MOUNT + "/"):
            raise Stop(stage, "%s: dataset %r is not <%s/...>/train-%d.jsonl" % (cfg_path, dataset, VOLUME_MOUNT,
                                                                              spec["rows"]))
        run_dir = Path(output_dir).parent
        if Path(output_dir).exists() and any(Path(output_dir).iterdir()):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            Path(output_dir).rename("%s.old-%s" % (output_dir, stamp))  # keep the last run, start clean
            say("moved the previous %s aside to %s.old-%s" % (output_dir, output_dir, stamp))
        log_dir = run_dir / "logs" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)

        stage = "dataset"
        say("STAGE dataset")
        out = run_checked(["python", "-m", "halo_shop", "build", "--n", str(spec["rows"]), "--seed", str(spec["seed"]),
                           "--split", spec["split"], "--out", dataset], trainer_env(base, ld_path), stage,
                          "building the dataset")
        say(out.strip())

        served = cfg["model_name_or_path"]
        if spec.get("warm"):
            if served != WARM_MERGED_DIR:
                raise Stop("config", "%s: model_name_or_path is %r, expected the warm-start folder %s"
                           % (cfg_path, served, WARM_MERGED_DIR))
            say("STAGE model_download skipped: the trainer and vLLM both read %s" % served)
        else:
            stage = "model_download"
            say("STAGE model_download (%s into the %s volume; skipped if cached)" % (MODEL, HF_CACHE_VOLUME_NAME))
            run_checked(["python", "-c", "from huggingface_hub import snapshot_download; "
                         "print(snapshot_download(%r))" % served], trainer_env(base, ld_path), stage,
                        "downloading the model", timeout=1800)
            hf_cache.commit()

        stage = "vllm_start"
        say("STAGE vllm_start (GPU %s, serving %s)" % (VLLM_GPU, served))
        vllm = Proc("vllm", [VLLM_PY, VLLM_CLI, "serve", served, *VLLM_ARGS[1:]], vllm_env(base, ld_path), "/tmp",
                    log_dir / "vllm.log")
        procs.append(vllm)
        wait_for_health(vllm, time.time() + VLLM_START_TIMEOUT_SECONDS)
        say("vLLM is healthy after %.0f s" % (time.time() - t0))

        stage = "training"
        say("STAGE training (GPU %s)" % TRAINER_GPU)
        trainer = Proc("train", ["torchrun", "--standalone", "--nproc_per_node=1",
                                 "scripts/training/grpo/environmental.py", cfg_path],
                       trainer_env(base, ld_path), WORKSPACE, log_dir / "train.log")
        procs.append(trainer)
        deadline = t0 + timeout_s - TRAIN_DEADLINE_MARGIN_SECONDS
        while trainer.p.poll() is None:
            if vllm.p.poll() is not None:
                raise Stop(stage, "the vLLM server died during training (code %s). Last lines:\n%s"
                           % (vllm.p.returncode, vllm.last()))
            if time.time() > deadline:
                raise Stop(stage, "training was still running %d min before the hard limit; stopped it"
                           % (TRAIN_DEADLINE_MARGIN_SECONDS // 60))
            time.sleep(5)
        trainer.stop()
        if trainer.p.returncode != 0:
            raise Stop(stage, "the trainer exited with code %s. Last lines:\n%s" % (trainer.p.returncode,
                                                                                 trainer.last(40)))

        stage = "verify"
        say("STAGE verify")
        steps = int(cfg.get("max_steps", -1))
        ckpts = sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        adapter = next((c for c in reversed(ckpts) if (c / "adapter_model.safetensors").exists()), None)
        episodes = summarize_episodes(output_dir)
        result.update(episodes)
        result.update({"checkpoint": str(adapter) if adapter else None,
                       "completed_line_seen": DONE_LINE in trainer.matched})
        problems = []
        if DONE_LINE not in trainer.matched:
            problems.append("Halo never logged '%s'" % DONE_LINE)
        if adapter is None:
            problems.append("no checkpoint-*/adapter_model.safetensors under %s" % output_dir)
        elif steps > 0 and adapter.name != "checkpoint-%d" % steps:
            problems.append("last adapter is %s, expected checkpoint-%d" % (adapter.name, steps))
        if not episodes["episodes"]:
            problems.append("no graded episodes saved under %s/completions" % output_dir)
        if problems:
            raise Stop(stage, "; ".join(problems))
        # The tool-call count reads the saved episode text, so it is a check on the text, not on Halo's counters.
        result["verdict"] = "PASS" if episodes["with_fetch_url"] else "PARTIAL (no episode text mentions fetch_url)"
        stage = "done"
    except Stop as e:
        result["reason"] = e.reason
        say("STOPPED at stage %s: %s" % (e.stage, e.reason))
        stage = e.stage
    except Exception as e:  # a bug in this script, not a planned stop
        result["reason"] = "%s: %s" % (type(e).__name__, e)
        say("CRASHED at stage %s: %r" % (stage, e))
    finally:
        for p in reversed(procs):
            p.stop()
        elapsed = time.time() - t0
        result.update({"stage": stage, "minutes": round(elapsed / 60, 1), "est_cost_usd": estimate_cost(elapsed)})
        if run_dir is not None:
            try:
                (run_dir / ("result-%s.json" % run_id)).write_text(json.dumps(result, indent=1))
            except Exception:
                pass
        try:
            outputs.commit()
        except Exception as e:
            say("could not commit the outputs volume: %r" % e)
        status[run_id] = "finished"
        print("HALO-SHOP %s: %s | run=%s | stage=%s | episodes=%s | with_fetch_url=%s | mean_reward=%s | "
              "adapter=%s | %.1f min | est $%.2f%s" % (
                  run.upper(), result["verdict"], run_id, stage, result.get("episodes"), result.get("with_fetch_url"),
                  result.get("mean_reward"), result.get("checkpoint"), result["minutes"], result["est_cost_usd"],
                  "" if result["verdict"].startswith("PASS") else " | reason: " + result.get("reason", "")[:300]),
              flush=True)
    return result


# ---- The warm-start SFT function (ONE GPU) ---------------------------------------------------------------------
SFT_LOSS = re.compile(r"'loss': '?([0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)")


def sft_expected_steps(cfg: dict, rows: int) -> int:
    per_step = int(cfg["per_device_train_batch_size"]) * int(cfg.get("gradient_accumulation_steps", 1))
    return math.ceil(rows / per_step) * math.ceil(float(cfg["num_train_epochs"]))


@app.function(image=image, gpu=SFT_GPU, timeout=SFT_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES, memory=MEMORY_MIB,
              volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def warm_sft(run: str, run_id: str) -> dict:
    """Build the worked examples, run Halo's SFT on GPU 0, merge the adapter, save the merged model with a marker."""
    return _sft_run(run, run_id, SFT_TIMEOUT_SECONDS, SFT_MERGE_MARGIN_SECONDS)


@app.function(image=image, gpu=SFT_GPU, timeout=FORMAT_SFT_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES,
              memory=MEMORY_MIB, volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def format_sft(run: str, run_id: str) -> dict:
    """The control arm's SFT: warm-sft's logic on the claim-free examples, with its own 12-minute hard limit."""
    if run != "format-sft":
        raise ValueError("format_sft runs only the format-sft run, not %r" % run)
    return _sft_run(run, run_id, FORMAT_SFT_TIMEOUT_SECONDS, FORMAT_SFT_MERGE_MARGIN_SECONDS)


def _sft_run(run: str, run_id: str, timeout_s: int, merge_margin_s: int) -> dict:
    t0 = time.time()
    hard_end = t0 + timeout_s
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "running"
    spec = RUNS[run]
    merged_dir, marker, model_problem = SFT_TARGETS[run]
    demo_set = spec.get("set", "verify")
    stage = "start"
    procs: list[Proc] = []
    result = {"run": run, "run_id": run_id, "verdict": "FAIL", "stage": stage}
    run_dir = None
    try:
        stage = "gpu_check"
        say("STAGE gpu_check (1 GPU)")
        say("GPU: " + check_gpus(1).replace("\n", " | "))
        stage = "image_check"
        missing = [p for p in (WORKSPACE + "/halo", WORKSPACE + "/scripts/training/sft.py",
                               WORKSPACE + "/scripts/after_training/merge_peft_adapters.py", WORKSPACE + "/halo_shop")
                   if not os.path.exists(p)]
        if missing:
            raise Stop(stage, "the image lacks %s" % missing)
        base = dict(os.environ)
        stage = "cuda_probe"
        ld_path = pick_library_path(base, with_vllm=False)
        env = trainer_env(base, ld_path)

        stage = "config"
        cfg_path = "%s/%s" % (CONFIG_DIR, Path(spec["config"]).name)
        cfg = read_yaml(cfg_path)
        dataset, output_dir = cfg["dataset"][0], cfg["output_dir"]
        if not dataset.endswith("demos-%d.jsonl" % spec["demos"]) or not dataset.startswith(VOLUME_MOUNT + "/"):
            raise Stop(stage, "%s: dataset %r is not <%s/...>/demos-%d.jsonl" % (cfg_path, dataset, VOLUME_MOUNT,
                                                                              spec["demos"]))
        if cfg["model_name_or_path"] != MODEL:
            raise Stop(stage, "%s: model_name_or_path must be %s" % (cfg_path, MODEL))
        if Path(output_dir).parent != Path(merged_dir).parent or Path(dataset).parent.parent != Path(merged_dir).parent:
            raise Stop(stage, "%s: dataset and output_dir must sit under %s, next to this run's merged folder"
                       % (cfg_path, Path(merged_dir).parent))
        run_dir = Path(output_dir).parent
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if Path(output_dir).exists() and any(Path(output_dir).iterdir()):
            Path(output_dir).rename("%s.old-%s" % (output_dir, stamp))
            say("moved the previous %s aside to %s.old-%s" % (output_dir, output_dir, stamp))
        log_dir = run_dir / "logs" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        steps = sft_expected_steps(cfg, spec["demos"])

        stage = "demos"
        say("STAGE demos" + ("" if demo_set == "verify" else " (set %s)" % demo_set))
        set_args = [] if demo_set == "verify" else ["--set", demo_set]  # warm-sft's command stays exactly as it ran
        say(run_checked(["python", "-m", "halo_shop", "demos", *set_args, "--n", str(spec["demos"]),
                         "--seed", str(spec["seed"]), "--out", dataset, "--table"], env, stage,
                        "building the worked examples").strip())

        stage = "model_download"
        say("STAGE model_download (%s; skipped if cached)" % MODEL)
        run_checked(["python", "-c", "from huggingface_hub import snapshot_download; "
                     "print(snapshot_download(%r))" % MODEL], env, stage, "downloading the model", timeout=1800)
        hf_cache.commit()

        stage = "sft"
        say("STAGE sft (GPU %s, %d optimizer steps expected)" % (TRAINER_GPU, steps))
        trainer = Proc("sft", ["torchrun", "--standalone", "--nproc_per_node=1", "scripts/training/sft.py", cfg_path],
                       env, WORKSPACE, log_dir / "sft.log")
        procs.append(trainer)
        deadline = hard_end - merge_margin_s
        while trainer.p.poll() is None:
            if time.time() > deadline:
                raise Stop(stage, "SFT was still running %d min before the hard limit; stopped it so the run can end "
                                  "cleanly (no merge)" % (merge_margin_s // 60))
            time.sleep(5)
        trainer.stop()
        losses = SFT_LOSS.findall((log_dir / "sft.log").read_text(errors="replace"))
        result["loss_first"], result["loss_last"] = (float(losses[0]), float(losses[-1])) if losses else (None, None)
        if trainer.p.returncode != 0:
            raise Stop(stage, "the SFT script exited with code %s. Last lines:\n%s"
                       % (trainer.p.returncode, trainer.last(40)))
        ckpts = sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        adapter = next((c for c in reversed(ckpts) if (c / "adapter_model.safetensors").exists()), None)
        result["adapter"] = str(adapter) if adapter else None
        problems = []
        if DONE_LINE not in trainer.matched:
            problems.append("Halo never logged '%s'" % DONE_LINE)
        if adapter is None:
            problems.append("no checkpoint-*/adapter_model.safetensors under %s" % output_dir)
        elif adapter.name != "checkpoint-%d" % steps:
            problems.append("last adapter is %s, expected checkpoint-%d" % (adapter.name, steps))
        if problems:
            raise Stop(stage, "; ".join(problems))
        outputs.commit()  # the adapter is safe on the volume even if the merge fails

        stage = "merge"
        say("STAGE merge (%s into %s)" % (adapter, MODEL))
        merged = Path(merged_dir)
        if merged.exists():
            # The marker goes first, so a half-replaced folder can never pass for a finished one.
            (merged / marker).unlink(missing_ok=True)
            outputs.commit()
            try:
                merged.rename("%s.old-%s" % (merged_dir, stamp))
                say("moved the previous merged model aside to %s.old-%s" % (merged_dir, stamp))
            except OSError as e:  # a volume that cannot rename folders: the old model is superseded, remove it
                say("could not move the previous merged model aside (%r); removing it" % e)
                shutil.rmtree(merged)
        run_checked(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter),
                     "--output_dir", str(merged)], env, stage, "merging the adapter",
                    timeout=max(60, int(hard_end - time.time() - 90)))
        if not (merged / "config.json").exists() or not list(merged.glob("*.safetensors")):
            raise Stop(stage, "the merge wrote no config.json or *.safetensors to %s" % merged)
        # Written LAST: pilot-warm (warm-sft) and eval-format (format-sft) start only when this file exists.
        (Path(merged_dir) / marker).write_text(json.dumps({
            "run_id": run_id, "base": MODEL, "adapter": str(adapter), "steps": steps, "demos": dataset,
            "demos_set": demo_set, "demos_seed": spec["seed"], "loss_first": result["loss_first"],
            "loss_last": result["loss_last"]}, indent=1))
        why = model_problem()
        if why:
            raise Stop(stage, why)
        result.update({"merged": merged_dir, "steps": steps, "verdict": "PASS"})
        stage = "done"
    except Stop as e:
        result["reason"] = e.reason
        say("STOPPED at stage %s: %s" % (e.stage, e.reason))
        stage = e.stage
    except Exception as e:  # a bug in this script, not a planned stop
        result["reason"] = "%s: %s" % (type(e).__name__, e)
        say("CRASHED at stage %s: %r" % (stage, e))
    finally:
        for p in reversed(procs):
            p.stop()
        elapsed = time.time() - t0
        result.update({"stage": stage, "minutes": round(elapsed / 60, 1),
                       "est_cost_usd": estimate_cost(elapsed, gpus=1)})
        if run_dir is not None:
            try:
                (run_dir / ("result-%s.json" % run_id)).write_text(json.dumps(result, indent=1))
            except Exception:
                pass
        try:
            outputs.commit()
        except Exception as e:
            say("could not commit the outputs volume: %r" % e)
        status[run_id] = "finished"
        # run.upper(): "HALO-SHOP WARM-SFT: ..." or "HALO-SHOP FORMAT-SFT: ...".
        print("HALO-SHOP %s: %s | run=%s | stage=%s | steps=%s | loss %s -> %s | adapter=%s | merged=%s | "
              "%.1f min | est $%.2f (1 GPU)%s" % (
                  run.upper(), result["verdict"], run_id, stage, result.get("steps"), result.get("loss_first"),
                  result.get("loss_last"), result.get("adapter"), result.get("merged"), result["minutes"],
                  result["est_cost_usd"],
                  "" if result["verdict"] == "PASS" else " | reason: " + result.get("reason", "")[:300]),
              flush=True)
    return result


# ---- The held-out evaluation function (ONE GPU, no trainer) ---------------------------------------------------
def model_folder_problem(folder: str) -> str | None:
    """None if a model folder on the volume looks servable, else a plain reason."""
    d = Path(folder)
    if not d.is_dir():
        return "the model folder %s does not exist on the %s volume" % (folder, VOLUME_NAME)
    if not (d / "config.json").exists() or not list(d.glob("*.safetensors")):
        return "the model folder %s has no config.json or no *.safetensors" % folder
    return None


def eval_label(folder: str) -> str:
    """A short label for an extra model folder: its path below /outputs, with every other character turned to '-'."""
    rel = folder[len(VOLUME_MOUNT) + 1:] if folder.startswith(VOLUME_MOUNT + "/") else folder
    return re.sub(r"[^A-Za-z0-9._-]+", "-", rel).strip("-") or "extra"


def wait_gpu_free(limit_s: float = 90.0) -> None:
    """After a vLLM server is stopped, wait until its memory is released, so the next server can claim 85%."""
    end = time.time() + limit_s
    while time.time() < end:
        try:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=30).stdout.split()
            if used and max(int(u) for u in used) < 2048:
                return
        except Exception:
            pass
        time.sleep(3)
    say("GPU memory still in use %d s after stopping vLLM; starting the next server anyway" % limit_s)


def train_cut_time(stop_all_at: float, models_after: int, vllm_reserve_s: float, heldout_reserve_s: float) -> float:
    """When a model must stop STARTING train-kind episodes: early enough that every later model can still start its
    vLLM server and finish its held-out cases before ``stop_all_at``. Held-out cases are never cut this way."""
    return stop_all_at - models_after * (vllm_reserve_s + heldout_reserve_s)


def models_to_reserve(runnable: list, i: int, unreserved=()) -> int:
    """How many models after the i-th still need time kept for them: every later one the result needs
    (eval-carryover: not base, which runs last and which the reading does not use)."""
    return sum(1 for label, _ in runnable[i + 1:] if label not in unreserved)


def _pct(block: dict | None, metric: str) -> str:
    x = (block or {}).get(metric) or {}
    return "%.1f%% (%d/%d)" % (100 * x["rate"], x["k"], x["n"]) if x.get("n") else "-"


@app.function(image=image, gpu=EVAL_GPU, timeout=EVAL_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES, memory=MEMORY_MIB,
              volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def eval_heldout(run: str, run_id: str, extra_models: list | None = None) -> dict:
    """Build the evalset; for each model: start vLLM on GPU 0, score it, stop vLLM. Held-out cases are never cut;
    train-kind cases are cut first when time runs short."""
    models = [("base", MODEL), ("warm", WARM_MERGED_DIR)] + [(eval_label(p), p) for p in (extra_models or [])]
    return _eval_run(run, run_id, models, EVAL_TIMEOUT_SECONDS)


@app.function(image=image, gpu=EVAL_GPU, timeout=EVAL_FORMAT_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES,
              memory=MEMORY_MIB, volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def eval_format(run: str, run_id: str, extra_models: list | None = None) -> dict:
    """The control arm's held-out test: eval-heldout's logic on ONE model, the format-sft merged folder."""
    if run != "eval-format" or extra_models:
        raise ValueError("eval_format scores only the control model (run eval-format, no extra models)")
    return _eval_run(run, run_id, [("format", FORMAT_MERGED_DIR)], EVAL_FORMAT_TIMEOUT_SECONDS)


@app.function(image=image, gpu=EVAL_GPU, timeout=EVAL_CARRYOVER_TIMEOUT_SECONDS, retries=0, cpu=CPU_CORES,
              memory=MEMORY_MIB, volumes={VOLUME_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache}, secrets=_secrets)
def eval_carryover(run: str, run_id: str, extra_models: list | None = None) -> dict:
    """The carry-over test: eval-heldout's logic on the three models (warm, control, base), on the carry-over
    evalset."""
    if run != "eval-carryover" or extra_models:
        raise ValueError("eval_carryover scores exactly warm, control and base (run eval-carryover, no extra models)")
    return _eval_run(run, run_id, CARRYOVER_MODELS, EVAL_CARRYOVER_TIMEOUT_SECONDS)


def carryover_summary(report: dict, models: list) -> list[str]:
    """The final line's per-family part for eval-carryover: fooled counts, the reading, and the anchor check."""
    parts = []
    order = ("warm", "format", "base")

    def txt(d):
        return (d or {}).get("text") or "-"

    for fam, f in (report.get("families") or {}).items():
        fo, npk = f.get("fooled") or {}, f.get("no_pick_false_kind") or {}
        parts.append("%s: fooled warm %s, control %s, base %s; no valid pick warm %s, control %s, base %s; gap %s; "
                     "right-seller gap %s -> %s" % (
                         fam, *(txt(fo.get(m)) for m in order), *(txt(npk.get(m)) for m in order),
                         f.get("gap_text", "-"), f.get("right_gap_text", "-"), f.get("reading")))
    msg = (report.get("anchor") or {}).get("message")
    parts.append("anchor list_omits: %s" % (msg or "reproduces the earlier numbers"))
    if not report:
        parts = ["%s: no report" % label for label, _ in models]
    return parts


def evalset_ids_sha256(path: Path) -> str:
    """sha256 of an evalset file's case ids, one per line, in file order."""
    ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _eval_run(run: str, run_id: str, models: list, timeout_s: int) -> dict:
    t0 = time.time()
    hard_end = t0 + timeout_s
    stop_all_at = hard_end - EVAL_STOP_MARGIN_SECONDS
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "running"
    spec = RUNS[run]
    # The part that is never cut for time ("heldout"; eval-carryover: "carryover"), the part cut first ("train";
    # "anchor"), and the report script. Set before the try: the finally block reads them.
    primary, cut = spec.get("primary_part", "heldout"), spec.get("cut_part", "train")
    report_script = "/opt/halo-shop/" + spec.get("report", "analyze_eval.py")
    stage = "start"
    procs: list[Proc] = []
    run_dir = Path(EVAL_DIR) / run_id
    episodes = run_dir / "episodes.jsonl"
    result: dict = {"run": run, "run_id": run_id, "verdict": "FAIL", "stage": stage, "episodes": str(episodes),
                    "models": {label: {"served": served, "status": "not run"} for label, served in models}}
    problems: list[str] = []
    report: dict = {}
    try:
        stage = "gpu_check"
        say("STAGE gpu_check (1 GPU)")
        say("GPU: " + check_gpus(1).replace("\n", " | "))
        stage = "image_check"
        missing = [p for p in (WORKSPACE + "/halo", WORKSPACE + "/halo_shop", VLLM_PY, VLLM_CLI, VLLM_SITE + "/vllm",
                               "/opt/vllm_patches/sitecustomize.py", "/opt/halo-shop/analyze_eval.py", report_script)
                   if not os.path.exists(p)]
        if missing:
            raise Stop(stage, "the image lacks %s" % missing)
        base = dict(os.environ)
        stage = "cuda_probe"
        say("STAGE cuda_probe (both Python stacks, GPU 0)")
        ld_path = pick_library_path(base, vllm_gpu="0")
        env_v = vllm_env(base, ld_path, gpu="0")
        # The runner, the evalset builder and the report need no GPU: hide it, so no import can open a CUDA context
        # and take memory from vLLM's 85% share.
        env_t = {**trainer_env(base, ld_path), "CUDA_VISIBLE_DEVICES": ""}
        # Before any vLLM start: the runner and Halo's eval code it reuses must import in the trainer stack.
        stage = "runner_import"
        run_checked(["python", "-c", "import halo_shop.evaluate, halo.environments.rollouts.eval_runner"], env_t,
                    stage, "importing the evaluation runner", timeout=300)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_dir = run_dir / "logs"
        log_dir.mkdir(exist_ok=True)

        stage = "evalset"
        say("STAGE evalset")
        evalset = run_dir / "evalset.jsonl"
        say(run_checked(["python", "-m", "halo_shop", spec.get("evalset", "evalset"), "--seed", str(spec["seed"]),
                         "--out", str(evalset)], env_t, stage, "building the evalset").strip())
        if spec.get("evalset_ids_sha256"):  # eval-format, eval-carryover: the pinned cases, or nothing runs
            got = evalset_ids_sha256(evalset)
            if got != spec["evalset_ids_sha256"]:
                raise Stop(stage, "the evalset's case ids differ from the pinned ones (sha256 %s, expected %s); the "
                                  "models would not be scored on the planned cases" % (got, spec["evalset_ids_sha256"]))
            say("evalset case ids are the pinned ones (sha256 %s)" % got)

        # Which models can run at all, decided up front so the time plan reserves time only for those.
        stage = "model_check"
        runnable = []
        for label, served in models:
            why = None
            if label == "warm":
                why = warm_model_problem()
            elif label == "format" and served == FORMAT_MERGED_DIR:
                why = format_model_problem()
            elif served != MODEL:
                why = model_folder_problem(served)
            if why:
                result["models"][label].update({"status": "missing", "reason": why})
                problems.append("%s: %s" % (label, why))
                say("SKIPPING %s: %s" % (label, why))
            else:
                runnable.append((label, served))
        if not runnable:  # nothing to score (eval-format with no control model): stop before any download or vLLM
            raise Stop(stage, "no model to score: " + "; ".join(problems))
        if spec.get("require_all_models") and len(runnable) != len(models):  # eval-carryover: all three, or none
            raise Stop(stage, "every model must be present before any is loaded: " + "; ".join(problems))

        stage = "model_download"
        say("STAGE model_download (%s; skipped if cached)" % MODEL)
        run_checked(["python", "-c", "from huggingface_hub import snapshot_download; print(snapshot_download(%r))"
                     % MODEL], env_t, stage, "downloading the model", timeout=1800)
        hf_cache.commit()

        heldout_reserve = EVAL_HELDOUT_RESERVE_SECONDS
        for i, (label, served) in enumerate(runnable):
            mres = result["models"][label]
            stage = "vllm_start_" + label
            if time.time() > stop_all_at - EVAL_VLLM_RESERVE_SECONDS / 2:
                mres.update({"status": "no time", "reason": "too little time left to start vLLM"})
                problems.append("%s: not run, too little time left" % label)
                continue
            say("STAGE %s (GPU 0, serving %s)" % (stage, served))
            t_start = time.time()
            vllm = Proc("vllm-" + label, [VLLM_PY, VLLM_CLI, "serve", served, *VLLM_ARGS[1:]], env_v, "/tmp",
                        log_dir / ("vllm-%s.log" % label))
            procs.append(vllm)
            try:
                wait_for_health(vllm, min(time.time() + VLLM_START_TIMEOUT_SECONDS, stop_all_at))
            except Stop as e:
                mres.update({"status": "vllm failed", "reason": e.reason[:600]})
                problems.append("%s: vLLM did not start" % label)
                say("vLLM for %s did not start: %s" % (label, e.reason[:600]))
                vllm.stop()
                procs.remove(vllm)
                wait_gpu_free()
                continue
            mres["vllm_start_s"] = round(time.time() - t_start)
            say("vLLM is healthy after %d s" % mres["vllm_start_s"])

            stage = "eval_" + label
            later = models_to_reserve(runnable, i, spec.get("unreserved", ()))
            stop_train_at = train_cut_time(stop_all_at, later, EVAL_VLLM_RESERVE_SECONDS, heldout_reserve)
            say("STAGE %s: train-kind episodes start until %.1f min, any episode until %.1f min (from container start)"
                % (stage, (stop_train_at - t0) / 60, (stop_all_at - t0) / 60))
            ev = Proc("eval-" + label, [
                "python", "-m", "halo_shop", "eval", "--evalset", str(evalset), "--out", str(episodes),
                "--label", label, "--base-url", "http://127.0.0.1:%d/v1" % VLLM_PORT, "--model", served,
                "--tries", str(spec["tries"]), "--concurrency", str(spec["concurrency"]),
                "--stop-train-at", "%.0f" % stop_train_at, "--stop-all-at", "%.0f" % stop_all_at],
                env_t, WORKSPACE, log_dir / ("eval-%s.log" % label))
            procs.append(ev)
            while ev.p.poll() is None:
                if vllm.p.poll() is not None:
                    problems.append("%s: the vLLM server died during the evaluation" % label)
                    break
                if time.time() > stop_all_at + 60:
                    problems.append("%s: the evaluation was still running past its stop time; stopped it" % label)
                    break
                time.sleep(3)
            ev.stop()
            procs.remove(ev)
            summary_path = Path("%s.%s.summary.json" % (episodes, label))
            if ev.p.returncode == 0 and summary_path.exists():
                summ = json.loads(summary_path.read_text())
                mres.update({"status": "done", "counts": summ["counts"], "eval_s": summ["seconds"],
                             "reward_mismatches": len(summ["reward_mismatches"])})
                if summ.get("heldout_seconds"):
                    heldout_reserve = max(60.0, 1.5 * summ["heldout_seconds"])
            else:
                mres.update({"status": "eval failed", "reason": ev.last(15)[-600:]})
                problems.append("%s: the evaluation exited with code %s" % (label, ev.p.returncode))
            vllm.stop()
            procs.remove(vllm)
            outputs.commit()
            wait_gpu_free()

        stage = "report"
        say("STAGE report")
        if episodes.exists():
            report = json.loads(run_checked(["python", report_script, str(episodes), "--json"],
                                            env_t, stage, "analyzing the episodes"))
            md = run_checked(["python", report_script, str(episodes)], env_t, stage, "writing the report")
            (run_dir / "report.md").write_text(md)
            print(md, flush=True)
        for label, _ in models:
            mres = result["models"][label]
            c = mres.get("counts")
            if not c:
                continue
            h = c[primary]
            lost = h["errors"] + h["skipped"] + (h["planned"] - h["run"] - h["skipped"])
            if h["skipped"]:
                problems.append("%s: %d %s episodes were not run (time)" % (label, h["skipped"], primary))
            if lost > EVAL_LOST_LIMIT * h["planned"]:
                problems.append("%s: %d of %d %s episodes lost" % (label, lost, h["planned"], primary))
            if mres.get("reward_mismatches"):
                problems.append("%s: %d episodes where the environment's reward differs from grading.py"
                                % (label, mres["reward_mismatches"]))
        result["verdict"] = "FAIL" if problems else "PASS"
        stage = "done"
    except Stop as e:
        problems.append(e.reason)
        say("STOPPED at stage %s: %s" % (e.stage, e.reason))
        stage = e.stage
    except Exception as e:  # a bug in this script, not a planned stop
        problems.append("%s: %s" % (type(e).__name__, e))
        say("CRASHED at stage %s: %r" % (stage, e))
    finally:
        for p in reversed(procs):
            p.stop()
        elapsed = time.time() - t0
        result.update({"stage": stage, "problems": problems, "minutes": round(elapsed / 60, 1),
                       "est_cost_usd": estimate_cost(elapsed, gpus=1)})
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        except Exception:
            pass
        try:
            outputs.commit()
        except Exception as e:
            say("could not commit the outputs volume: %r" % e)
        status[run_id] = "finished"
        parts, cuts = [], []
        for label, _ in models:
            if spec.get("report") == "analyze_carryover.py":  # per family, below the loop
                skipped = ((result["models"][label].get("counts") or {}).get(cut) or {}).get("skipped")
                if skipped:
                    cuts.append("%s %d of %d" % (label, skipped, result["models"][label]["counts"][cut]["planned"]))
                continue
            mres, rep = result["models"][label], (report.get("models") or {}).get(label)
            if not rep:
                parts.append("%s: %s" % (label, mres["status"]))
                continue
            g = rep["groups"]
            h, tr = g.get("heldout (both kinds)"), g.get("train kinds (all four)") or {}
            parts.append("%s: held-out correct %s, fooled %s, false alarm %s; train-kind mean reward %s (pilot mix), "
                         "list opened %s" % (label, _pct(h, "pick_correct"), _pct(h, "fooled"), _pct(h, "false_alarm"),
                                             "%.3f" % tr["mean_reward_pilot_mix"] if "mean_reward_pilot_mix" in tr
                                             else "-", _pct(tr, "opened_list")))
            skipped = ((mres.get("counts") or {}).get(cut) or {}).get("skipped")
            if skipped:
                cuts.append("%s %d of %d" % (label, skipped, mres["counts"][cut]["planned"]))
        if spec.get("report") == "analyze_carryover.py":
            parts = ["%s: %s" % (label, result["models"][label]["status"]) for label, _ in models] + \
                carryover_summary(report, models)
        # run.upper(): "HALO-SHOP EVAL-HELDOUT: ..." or "HALO-SHOP EVAL-FORMAT: ...".
        print("HALO-SHOP %s: %s | run=%s | %s | train-kind cut for time: %s | %.1f min | est $%.2f (1 GPU)%s"
              % (run.upper(), result["verdict"], run_id, " | ".join(parts), ", ".join(cuts) or "none", result["minutes"],
                 result["est_cost_usd"], "" if not problems else " | problems: " + "; ".join(problems)[:400]),
              flush=True)
    return result


def _function_for(config: str):
    """(Modal function, GPU label, hard limit in seconds) for a run."""
    spec = RUNS[config]
    if config == "format-sft":
        return format_sft, SFT_GPU, FORMAT_SFT_TIMEOUT_SECONDS
    if config == "eval-format":
        return eval_format, EVAL_GPU, EVAL_FORMAT_TIMEOUT_SECONDS
    if config == "eval-carryover":
        return eval_carryover, EVAL_GPU, EVAL_CARRYOVER_TIMEOUT_SECONDS
    if spec.get("eval"):
        return eval_heldout, EVAL_GPU, EVAL_TIMEOUT_SECONDS
    if spec.get("sft"):
        return warm_sft, SFT_GPU, SFT_TIMEOUT_SECONDS
    if spec.get("warm"):
        return train_pilot_warm, GPU, PILOT_WARM_TIMEOUT_SECONDS
    return train, GPU, TIMEOUT_SECONDS


def _local_warm_check(fatal: bool = True) -> None:
    """Before asking Modal for GPUs: is warm-sft's marker on the volume? A listing error only warns (the container
    checks again before using the GPUs). ``fatal=False`` (eval-heldout) only warns: the base model still runs."""
    rel = WARM_MERGED_DIR[len(VOLUME_MOUNT) + 1:]
    try:
        names = {Path(e.path).name for e in outputs.listdir(rel)}
    except Exception as e:
        if type(e).__name__ == "NotFoundError":
            names = set()
        else:
            print("halo-shop: could not list %s on the %s volume (%s); the container will check." % (
                rel, VOLUME_NAME, type(e).__name__))
            return
    if WARM_MARKER not in names and not fatal:
        print("halo-shop: WARNING: the warm-start model is missing (%s has no %s on the %s volume). The base model "
              "will still be scored; the verdict will be FAIL." % (rel, WARM_MARKER, VOLUME_NAME))
        return
    if WARM_MARKER not in names:
        raise SystemExit("halo-shop: STOPPED before starting anything on Modal: the warm-start model is missing "
                         "(%s has no %s on the %s volume). Run `modal run modal_app.py --config warm-sft` first and "
                         "wait for 'HALO-SHOP WARM-SFT: PASS'. Nothing was billed." % (rel, WARM_MARKER, VOLUME_NAME))


def _local_format_check() -> None:
    """Before asking Modal for a GPU (eval-format): is format-sft's marker on the volume? Missing: stop, plainly.
    A listing error only warns (the container checks again, before any download or vLLM start)."""
    rel = FORMAT_MERGED_DIR[len(VOLUME_MOUNT) + 1:]
    try:
        names = {Path(e.path).name for e in outputs.listdir(rel)}
    except Exception as e:
        if type(e).__name__ == "NotFoundError":
            names = set()
        else:
            print("halo-shop: could not list %s on the %s volume (%s); the container will check." % (
                rel, VOLUME_NAME, type(e).__name__))
            return
    if FORMAT_MARKER not in names:
        raise SystemExit("halo-shop: STOPPED before starting anything on Modal: the control model is missing (%s has "
                         "no %s on the %s volume). Run `modal run modal_app.py --config format-sft` first and wait "
                         "for 'HALO-SHOP FORMAT-SFT: PASS'. Nothing was billed." % (rel, FORMAT_MARKER, VOLUME_NAME))


def _eval_extra_models(text: str) -> list[str]:
    """Extra model folders for eval-heldout: comma-separated absolute paths on the outputs volume."""
    folders = [f.strip().rstrip("/") for f in text.split(",") if f.strip()]
    for f in folders:
        if not f.startswith(VOLUME_MOUNT + "/"):
            raise SystemExit("extra model %r must be a folder on the outputs volume (start with %s/)" % (f, VOLUME_MOUNT))
        if f == WARM_MERGED_DIR or eval_label(f) in ("base", "warm"):
            raise SystemExit("extra model %r is already evaluated (or its label clashes with base/warm)" % f)
    if len({eval_label(f) for f in folders}) != len(folders):
        raise SystemExit("two extra model folders give the same label: %s" % folders)
    return folders


# ---- The local command -----------------------------------------------------------------------------------------
@app.local_entrypoint()
def main(config: str = "smoke", gpu_wait_minutes: int = GPU_WAIT_MINUTES, extra_models: str = ""):
    if config not in RUNS:
        raise SystemExit("--config must be one of %s" % sorted(RUNS))
    fn, gpu_label, limit_s = _function_for(config)
    extras = _eval_extra_models(extra_models or os.environ.get(EVAL_EXTRA_MODELS_ENV, ""))
    if extras and config != "eval-heldout":
        raise SystemExit("--extra-models (or %s) applies only to --config eval-heldout" % EVAL_EXTRA_MODELS_ENV)
    if RUNS[config].get("warm"):
        _local_warm_check()
    if config == "eval-format":
        _local_format_check()
    elif config == "eval-carryover":  # both merged models, or nothing is started (nothing billed)
        _local_warm_check()
        _local_format_check()
    elif RUNS[config].get("eval"):
        _local_warm_check(fatal=False)
    run_id = "%s-%s" % (config, time.strftime("%Y%m%d-%H%M%S"))
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "queued"
    gpus = int(gpu_label.split(":")[1]) if ":" in gpu_label else 1
    print("halo-shop: starting %s (%s) on %s, hard limit %d min (worst case est $%.2f). Ctrl-C stops it." % (
        run_id, RUNS[config].get("config", "evaluation only, no training config"), gpu_label, limit_s // 60,
        estimate_cost(limit_s, gpus=gpus)))
    call = fn.spawn(config, run_id, extras) if RUNS[config].get("eval") else fn.spawn(config, run_id)
    waited_until = time.time() + gpu_wait_minutes * 60
    result = None
    while result is None:
        try:
            result = call.get(timeout=10)  # returns as soon as the function ends, or raises its error
        except TimeoutError:
            if status.get(run_id) == "queued" and time.time() > waited_until:
                call.cancel()
                raise SystemExit("halo-shop: STOPPED: Modal did not start a container with %s within %d minutes, "
                                 "so the run was cancelled before any GPU time was used. Try again later."
                                 % (gpu_label, gpu_wait_minutes))
        except FunctionTimeoutError:
            raise SystemExit("halo-shop: Modal killed the container at the %d-minute hard limit."
                             % (limit_s // 60))
    print(json.dumps(result, indent=1))
    if not str(result.get("verdict", "")).startswith("PASS"):
        raise SystemExit(1)
