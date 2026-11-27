"""Run a halo-shop job on Modal. RL runs: one container, 2 GPUs, a hard 60-minute limit (20 for pilot-warm).

    modal run modal_app.py                  # the smoke test (configs/smoke.yaml): 2 training updates, then stop
    modal run modal_app.py --config train   # the full-run draft (configs/train.yaml), UNTESTED
    modal run modal_app.py --config warm-sft     # WARM START 1/2: SFT on 400 worked examples, ONE H100, hard 25 min
    modal run modal_app.py --config pilot-warm   # WARM START 2/2: the pilot from the merged SFT model, hard 20 min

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
SFT_MERGE_MARGIN_SECONDS = 8 * 60              # warm-sft: stop SFT this long before the hard limit, to merge and save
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
}
# Where warm-sft saves the merged model, and the file it writes there LAST (so its presence means the save finished).
WARM_MERGED_DIR = "/outputs/halo-shop-warm/merged"
WARM_MARKER = "halo-shop-warm-sft.json"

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


def vllm_env(base: dict, ld_path: str) -> dict:
    env = dict(base)
    env.update(NCCL_ENV)
    env.update(VLLM_ENV)
    # Drop the trainer's torch/TensorRT library folders: vLLM must load its own torch's libraries.
    ld = ":".join(p for p in ld_path.split(":") if p and "dist-packages" not in p)
    env.update({"CUDA_VISIBLE_DEVICES": VLLM_GPU, "LD_LIBRARY_PATH": ld, "HF_HOME": HF_CACHE_MOUNT,
                "PATH": VLLM_VENV + "/bin:" + env.get("PATH", "")})
    env.pop("PYTHONHOME", None)
    return env


CUDA_PROBE = ("import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; "
              "x = torch.ones(1024, device='cuda'); assert float(x.sum()) == 1024.0; "
              "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))")


def pick_library_path(base: dict, with_vllm: bool = True) -> str:
    """The trainer image puts CUDA's forward-compatibility libraries on LD_LIBRARY_PATH; NVIDIA's entrypoint
    normally removes them when the machine's driver is new enough. Try as-is, then without them."""
    ld = base.get("LD_LIBRARY_PATH", "")
    without_compat = ":".join(p for p in ld.split(":") if p and "cuda/compat" not in p)
    errors = []
    for candidate in (ld, without_compat):
        ok = True
        stacks = (("trainer", "python", trainer_env), ("vLLM", VLLM_PY, vllm_env))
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


def warm_model_problem(merged_dir: str = WARM_MERGED_DIR) -> str | None:
    """None if warm-sft's merged model is complete on the (mounted) volume, else a plain reason."""
    d = Path(merged_dir)
    if not (d / WARM_MARKER).exists():
        return ("the warm-start model is missing: %s has no %s. Run `modal run modal_app.py --config warm-sft` first "
                "and wait for 'HALO-SHOP WARM-SFT: PASS'." % (merged_dir, WARM_MARKER))
    missing = [n for n in ("config.json", "tokenizer_config.json") if not (d / n).exists()]
    if missing or not list(d.glob("*.safetensors")):
        return "the warm-start folder %s is incomplete (missing %s)" % (merged_dir, missing or "*.safetensors")
    return None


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
    t0 = time.time()
    hard_end = t0 + SFT_TIMEOUT_SECONDS
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "running"
    spec = RUNS[run]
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
        run_dir = Path(output_dir).parent
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if Path(output_dir).exists() and any(Path(output_dir).iterdir()):
            Path(output_dir).rename("%s.old-%s" % (output_dir, stamp))
            say("moved the previous %s aside to %s.old-%s" % (output_dir, output_dir, stamp))
        log_dir = run_dir / "logs" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        steps = sft_expected_steps(cfg, spec["demos"])

        stage = "demos"
        say("STAGE demos")
        say(run_checked(["python", "-m", "halo_shop", "demos", "--n", str(spec["demos"]), "--seed", str(spec["seed"]),
                         "--out", dataset, "--table"], env, stage, "building the worked examples").strip())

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
        deadline = hard_end - SFT_MERGE_MARGIN_SECONDS
        while trainer.p.poll() is None:
            if time.time() > deadline:
                raise Stop(stage, "SFT was still running %d min before the hard limit; stopped it so the run can end "
                                  "cleanly (no merge)" % (SFT_MERGE_MARGIN_SECONDS // 60))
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
        merged = Path(WARM_MERGED_DIR)
        if merged.exists():
            # The marker goes first, so a half-replaced folder can never pass for a finished one.
            (merged / WARM_MARKER).unlink(missing_ok=True)
            outputs.commit()
            try:
                merged.rename("%s.old-%s" % (WARM_MERGED_DIR, stamp))
                say("moved the previous merged model aside to %s.old-%s" % (WARM_MERGED_DIR, stamp))
            except OSError as e:  # a volume that cannot rename folders: the old model is superseded, remove it
                say("could not move the previous merged model aside (%r); removing it" % e)
                shutil.rmtree(merged)
        run_checked(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter),
                     "--output_dir", str(merged)], env, stage, "merging the adapter",
                    timeout=max(60, int(hard_end - time.time() - 90)))
        if not (merged / "config.json").exists() or not list(merged.glob("*.safetensors")):
            raise Stop(stage, "the merge wrote no config.json or *.safetensors to %s" % merged)
        # Written LAST: pilot-warm starts only when this file exists.
        (Path(WARM_MERGED_DIR) / WARM_MARKER).write_text(json.dumps({
            "run_id": run_id, "base": MODEL, "adapter": str(adapter), "steps": steps, "demos": dataset,
            "demos_seed": spec["seed"], "loss_first": result["loss_first"], "loss_last": result["loss_last"]},
            indent=1))
        why = warm_model_problem()
        if why:
            raise Stop(stage, why)
        result.update({"merged": WARM_MERGED_DIR, "steps": steps, "verdict": "PASS"})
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
        print("HALO-SHOP WARM-SFT: %s | run=%s | stage=%s | steps=%s | loss %s -> %s | adapter=%s | merged=%s | "
              "%.1f min | est $%.2f (1 GPU)%s" % (
                  result["verdict"], run_id, stage, result.get("steps"), result.get("loss_first"),
                  result.get("loss_last"), result.get("adapter"), result.get("merged"), result["minutes"],
                  result["est_cost_usd"],
                  "" if result["verdict"] == "PASS" else " | reason: " + result.get("reason", "")[:300]),
              flush=True)
    return result


def _function_for(config: str):
    """(Modal function, GPU label, hard limit in seconds) for a run."""
    spec = RUNS[config]
    if spec.get("sft"):
        return warm_sft, SFT_GPU, SFT_TIMEOUT_SECONDS
    if spec.get("warm"):
        return train_pilot_warm, GPU, PILOT_WARM_TIMEOUT_SECONDS
    return train, GPU, TIMEOUT_SECONDS


def _local_warm_check() -> None:
    """Before asking Modal for GPUs: is warm-sft's marker on the volume? A listing error only warns (the container
    checks again before using the GPUs)."""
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
    if WARM_MARKER not in names:
        raise SystemExit("halo-shop: STOPPED before starting anything on Modal: the warm-start model is missing "
                         "(%s has no %s on the %s volume). Run `modal run modal_app.py --config warm-sft` first and "
                         "wait for 'HALO-SHOP WARM-SFT: PASS'. Nothing was billed." % (rel, WARM_MARKER, VOLUME_NAME))


# ---- The local command -----------------------------------------------------------------------------------------
@app.local_entrypoint()
def main(config: str = "smoke", gpu_wait_minutes: int = GPU_WAIT_MINUTES):
    if config not in RUNS:
        raise SystemExit("--config must be one of %s" % sorted(RUNS))
    fn, gpu_label, limit_s = _function_for(config)
    if RUNS[config].get("warm"):
        _local_warm_check()
    run_id = "%s-%s" % (config, time.strftime("%Y%m%d-%H%M%S"))
    status = modal.Dict.from_name(STATUS_DICT_NAME, create_if_missing=True)
    status[run_id] = "queued"
    print("halo-shop: starting %s (%s) on %s, hard limit %d min. Ctrl-C stops it." % (
        run_id, RUNS[config]["config"], gpu_label, limit_s // 60))
    call = fn.spawn(config, run_id)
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
