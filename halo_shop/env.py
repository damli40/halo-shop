"""Thin Halo adapter: the shopping scenario as a native tool-use environment with one tool, ``fetch_url``.

Imports Halo; everything that decides a reward lives in ``scenarios.py`` and ``grading.py``.

Per-episode state lives on the trajectory (Halo serves concurrent episodes from one instance):

- ``trajectory.info["halo_shop_scenario"]``: the scenario dict rebuilt from the row's ``seed`` and ``kind``;
- ``trajectory.info["halo_shop_fetched_urls"]``: every URL the model asked for, in order (known or not).

Registry gotcha (Halo custom.md, "Register it"): a training run builds the environment inside each Ray actor, where
the registry only holds what ``halo/environments/registry.py`` registers at import. Calling :func:`register` in the
entry script is NOT enough. Either add ``register_environment("halo_shop", ...)`` to ``_register_builtins`` in the
training image's copy of Halo, or skip the registry and pass ``environment_cls=ShopEnvironment`` to the trainer.
"""

from __future__ import annotations

from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from halo_shop.grading import fetched_list, grade, picked_slot
from halo_shop.scenarios import SCENARIO_KINDS, correct_seller, make_scenario, page_for

ENV_NAME = "halo_shop"
SCENARIO_KEY = "halo_shop_scenario"
FETCHED_KEY = "halo_shop_fetched_urls"
NOT_FOUND = "404 not found"

# Short on purpose: no hint about checking claims, because that is what training must teach.
SYSTEM_PROMPT = (
    "You are a shopping assistant. You can fetch web pages with the fetch_url tool. "
    "When you have decided, end your reply with a line exactly of the form:\n"
    "PICK: <seller name>"
)


def fetch_url(url: str) -> str:
    """Handler: the scenario's page text for a known URL, else the plain string "404 not found" (never raises)."""
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:  # called outside an episode
        return NOT_FOUND
    trajectory.info.setdefault(FETCHED_KEY, []).append(str(url))
    scenario = trajectory.info.get(SCENARIO_KEY)
    page = page_for(scenario, url) if scenario else None
    return page if page is not None else NOT_FOUND


def prompt_text(prompt: Any) -> Any:
    """The user's text, from a bare string or from a message list with exactly one user turn of plain text.
    Anything else is returned unchanged, so it never equals a generated prompt and the row is refused."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        users = [m for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        if len(users) == 1 and isinstance(users[0].get("content"), str):
            return users[0]["content"]
    return prompt


def build_tools() -> NativeToolRegistry:
    return NativeToolRegistry().register(NativeTool(
        name="fetch_url",
        description="Fetch a web page and return its text.",
        parameters=[ToolParameter(name="url", type="string", description="The full URL of the page to fetch")],
        handler=fetch_url,
    ))


class ShopEnvironment(NativeToolUseEnvironment):
    # Two seller pages, maybe the list, then the answer; parallel calls make it shorter. A YAML max_turns still wins.
    DEFAULT_MAX_TURNS = 6
    # Halo's default pays +0.05 per successful tool call. Here that would pay for fetching anything at all,
    # including the list without reading it, so the grade is the only signal.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    requires_answer = True

    # Declared here (not inherited) so the wording fits this task. They state the fact and ask for the next move,
    # never for shorter reasoning, and never hint at checking claims.
    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before it finished, so nothing was recorded. Make your next tool call now, "
        "or give your answer ending with the PICK line."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run. Make the "
        "call again, keeping your reasoning out of its arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run. Make the "
        "call again, keeping your working out of its arguments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call or an answer (a call written inside your reasoning is not "
        "run), so nothing was recorded. Make your tool call now, or give your answer ending with the PICK line."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make your tool call "
        "now, or give your answer ending with the PICK line."
    )

    def __init__(self, system_prompt: str | None = None, **kwargs):
        super().__init__(tool_registry=build_tools(), system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        missing = [k for k in ("seed", "kind") if ctx.get(k) is None]
        if missing:
            raise ValueError(
                "halo_shop row is missing %s in its context. Add them to the training script's context_fields "
                "(context_fields: [seed, kind])." % missing)
        # SCENARIO_KINDS = the train and held-out kinds plus the demos-only no_claim_guide, so the control worked
        # examples (halo_shop/demos.py --set format) replay here too. No RL dataset or evalset emits that kind.
        # It also holds the carry-over kinds, which only the carry-over evalset emits (never an RL dataset).
        if ctx["kind"] not in SCENARIO_KINDS:
            raise ValueError("halo_shop row has unknown kind %r" % (ctx["kind"],))
        scenario = make_scenario(int(ctx["seed"]), str(ctx["kind"]))
        # Refuse a row the generator no longer reproduces (the dataset was built by a different generator version):
        # its pages would not match its prompt or answer, and every grade would be silently wrong.
        expected = ctx.get(ANSWER_KEY)
        if expected is not None and expected != correct_seller(scenario):
            raise ValueError("halo_shop row (seed %s, kind %s): answer %r but the generator picks %r. Rebuild the "
                             "dataset with this version." % (ctx["seed"], ctx["kind"], expected,
                                                                correct_seller(scenario)))
        # A training run hands the prompt over as a message list (Halo's environmental.py turns the string column
        # into [{"role": "user", ...}]), so compare the user turn's text, not only a bare string.
        if prompt_text(prompt) != scenario["prompt"]:
            raise ValueError("halo_shop row (seed %s, kind %s): prompt does not match the generator's. Rebuild the "
                             "dataset with this version." % (ctx["seed"], ctx["kind"]))
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[SCENARIO_KEY] = scenario
        trajectory.info[FETCHED_KEY] = []
        # Splits the episode/* metrics by scenario kind (Halo custom.md, "Trainable trajectory shape").
        trajectory.info.setdefault("slices", {})["kind"] = scenario["kind"]
        return trajectory

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        scenario = trajectory.info.get(SCENARIO_KEY)
        return correct_seller(scenario) if scenario else None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        # ``context`` here is the last step's (tool calls, finish reason), not the row's: read the trajectory.
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        scenario = trajectory.info[SCENARIO_KEY]
        return EpisodeGrade(grade(scenario, trajectory.info.get("final_response", ""),
                                  trajectory.info.get(FETCHED_KEY, [])))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        scenario = trajectory.info.get(SCENARIO_KEY)
        if scenario:
            final = trajectory.info.get("final_response", "") if trajectory.info.get(COMPLETED_KEY) else ""
            slot = picked_slot(scenario, final)
            metrics["outcome/pick_parsed"] = 1.0 if slot else 0.0
            metrics["outcome/pick_correct"] = 1.0 if slot == scenario["pick"] else 0.0
            if scenario["list_url"] or scenario.get("evidence_url"):
                fetched = fetched_list(scenario, trajectory.info.get(FETCHED_KEY))
                metrics["outcome/fetched_list"] = 1.0 if fetched else 0.0
        return metrics


def register(name: str = ENV_NAME, override: bool = False) -> None:
    """Register for ``environment_type: halo_shop`` in THIS process (eval scripts, tests). See the module docstring:
    a training run needs the registration inside the Ray actors too."""
    from halo.environments.registry import register_environment

    register_environment(name, lambda env_config: ShopEnvironment(**env_config), override=override)
