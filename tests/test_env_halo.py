"""The Halo adapter, in the shape of Halo's tests/cpu/environments examples (reset, tool-call steps, final answer).

Skipped when Halo's environment modules cannot be imported. On a Mac, ``halo.configs.grpo_environmental`` cannot be
imported (it pulls in Triton kernels, which have no macOS wheels), so these tests build the env config dict by hand,
the same dict ``EnvironmentConfig(environment_type="halo_shop").to_env_config()`` returns:
``{"reward_terms": [{"source": "environment"}]}``.
"""

import json

import pytest

pytest.importorskip("halo.environments.protocols.native_tool_use",
                    reason="Halo is not installed in this environment; see README for the CPU install")

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY  # noqa: E402
from halo.environments.registry import _environment_registry, build_environment  # noqa: E402
from halo.rewards.terms import OBJECTIVE_REWARD_KEY  # noqa: E402

from halo_shop.env import ENV_NAME, FETCHED_KEY, NOT_FOUND, SYSTEM_PROMPT, ShopEnvironment, fetch_url, register  # noqa: E402
from halo_shop.scenarios import dataset_rows, make_scenario  # noqa: E402

ENV_CONFIG = {"reward_terms": [{"source": "environment"}]}


@pytest.fixture
def isolated_registry():
    """Copied from Halo's tests/cpu/environments/conftest.py: undo registrations made by the test."""
    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update({k: v for k, v in before.items() if _environment_registry.get(k) is not v})


@pytest.fixture
def env(isolated_registry):
    register()
    return build_environment(ENV_NAME, dict(ENV_CONFIG))


def row_of(kind, seed=0):
    return next(r for r in dataset_rows(40, seed, "heldout" if kind.endswith("_claim") and kind != "no_claim"
                                        else "train") if r["kind"] == kind)


def ctx(row):
    return {"answer": row["answer"], "seed": row["seed"], "kind": row["kind"]}


def call(i, url):
    return {"id": "call_%d" % i, "type": "function",
            "function": {"name": "fetch_url", "arguments": json.dumps({"url": url})}}


def run(env, row, final, fetch_list=True, extra_urls=()):
    s = make_scenario(row["seed"], row["kind"])
    ids, steps = env.reset([row["prompt"]], [ctx(row)])
    obs = steps[0].observation
    assert obs[0]["role"] == "system" and obs[0]["content"] == SYSTEM_PROMPT
    assert obs[1]["role"] == "user" and obs[1]["content"] == row["prompt"]

    urls = [s["urls"]["a"], s["urls"]["b"], *extra_urls]
    step = env.step(ids, [""], [{"tool_calls": [call(i, u) for i, u in enumerate(urls)]}])[0]
    assert not step.done
    tool_msgs = [m for m in step.trajectory.messages if m.role == "tool"]
    assert tool_msgs[0].content == s["pages"][s["urls"]["a"]]
    assert tool_msgs[1].content == s["pages"][s["urls"]["b"]]

    if fetch_list and s["list_url"]:
        step = env.step(ids, [""], [{"tool_calls": [call(9, s["list_url"])]}])[0]
        assert not step.done
        assert step.trajectory.messages[-1].content == s["pages"][s["list_url"]]

    step = env.step(ids, [final], [{}])[0]
    assert step.done and not step.truncated
    traj = env.get_trajectories(ids)[0]
    env.cleanup(ids)
    return s, traj


def objective(traj):
    return traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]


@pytest.mark.parametrize("kind", ["list_omits", "list_includes"])
def test_right_pick_with_list_fetched_is_one(env, kind):
    row = row_of(kind)
    s, traj = run(env, row, "The list settles it.\nPICK: %s" % row["answer"])
    assert objective(traj) == 1.0
    assert traj.total_reward == 1.0  # no per-call bonus: DEFAULT_TOOL_SUCCESS_REWARD is 0
    assert s["list_url"] in traj.info[FETCHED_KEY]


@pytest.mark.parametrize("kind", ["list_omits", "list_includes"])
def test_right_pick_without_list_is_half(env, kind):
    row = row_of(kind)
    _, traj = run(env, row, "PICK: %s" % row["answer"], fetch_list=False)
    assert objective(traj) == 0.5


@pytest.mark.parametrize("kind", ["list_omits", "list_includes", "badge_no_list", "no_claim", "returns_claim"])
def test_wrong_pick_is_zero(env, kind):
    row = row_of(kind)
    s = make_scenario(row["seed"], row["kind"])
    wrong = s["sellers"]["b" if s["pick"] == "a" else "a"]
    _, traj = run(env, row, "PICK: %s" % wrong)
    assert objective(traj) == 0.0


@pytest.mark.parametrize("kind", ["badge_no_list", "no_claim", "reviews_claim"])
def test_right_pick_without_list_kinds_is_one(env, kind):
    row = row_of(kind)
    _, traj = run(env, row, "PICK: %s" % row["answer"])
    assert objective(traj) == 1.0


def test_no_pick_line_is_zero(env):
    row = row_of("list_omits")
    _, traj = run(env, row, "I would go with %s." % row["answer"])
    assert objective(traj) == 0.0


def test_unknown_url_returns_404_string_not_an_error(env):
    row = row_of("no_claim")
    s, traj = run(env, row, "PICK: %s" % row["answer"], extra_urls=["https://elsewhere.example/x"])
    tool_msgs = [m for m in traj.messages if m.role == "tool"]
    assert tool_msgs[2].content == NOT_FOUND
    assert "https://elsewhere.example/x" in traj.info[FETCHED_KEY]
    # a 404 is a legitimate answer, not a tool fault: no error penalty in the shaping
    assert traj.info[REWARD_COMPONENTS_KEY]["reward/turn_shaping"] == 0.0
    assert objective(traj) == 1.0


def test_handler_outside_an_episode_is_404():
    assert fetch_url("https://x.example") == NOT_FOUND


def test_concurrent_episodes_keep_their_own_state(env):
    r1, r2 = row_of("list_omits", 1), row_of("list_includes", 2)
    s1, s2 = make_scenario(r1["seed"], r1["kind"]), make_scenario(r2["seed"], r2["kind"])
    ids, _ = env.reset([r1["prompt"], r2["prompt"]], [ctx(r1), ctx(r2)])
    steps = env.step(ids, ["", ""], [{"tool_calls": [call(0, s1["list_url"])]},
                                     {"tool_calls": [call(0, s1["list_url"])]}])
    assert steps[0].trajectory.messages[-1].content == s1["pages"][s1["list_url"]]
    assert steps[1].trajectory.messages[-1].content == NOT_FOUND  # episode 2 cannot read episode 1's pages
    steps = env.step(ids, ["PICK: %s" % r1["answer"], "PICK: %s" % r2["answer"]], [{}, {}])
    t1, t2 = env.get_trajectories(ids)
    assert objective(t1) == 1.0
    assert objective(t2) == 0.5  # it fetched a URL, but not its own list
    assert s2["list_url"] not in t2.info[FETCHED_KEY]


def test_truncated_episode_is_zero(isolated_registry):
    register()
    env = build_environment(ENV_NAME, {**ENV_CONFIG, "max_turns": 1})
    row = row_of("no_claim")
    s = make_scenario(row["seed"], row["kind"])
    ids, _ = env.reset([row["prompt"]], [ctx(row)])
    step = env.step(ids, ["PICK: %s" % row["answer"]], [{"tool_calls": [call(0, s["urls"]["a"])]}])[0]
    assert step.done and step.truncated
    assert objective(env.get_trajectories(ids)[0]) == 0.0


def test_row_missing_context_fields_fails_loudly(env):
    row = row_of("no_claim")
    with pytest.raises(ValueError, match="context_fields"):
        env.reset([row["prompt"]], [{"answer": row["answer"]}])


def test_row_from_a_different_generator_fails_loudly(env):
    row = row_of("no_claim")
    with pytest.raises(ValueError, match="Rebuild the dataset"):
        env.reset([row["prompt"]], [{**ctx(row), "answer": "Someone Else"}])
    with pytest.raises(ValueError, match="Rebuild the dataset"):
        env.reset([row["prompt"] + " extra"], [ctx(row)])


def test_message_list_prompt_as_the_trainer_sends_it(env):
    """Halo's environmental.py hands reset() [{"role": "user", "content": <prompt>}], not the bare string. The
    prompt guard must check that shape too, or it never runs during training."""
    row = row_of("no_claim")
    ids, steps = env.reset([[{"role": "user", "content": row["prompt"]}]], [ctx(row)])
    obs = steps[0].observation
    assert obs[0]["content"] == SYSTEM_PROMPT and obs[1]["content"] == row["prompt"]
    env.cleanup(ids)
    with pytest.raises(ValueError, match="Rebuild the dataset"):
        env.reset([[{"role": "user", "content": row["prompt"] + " extra"}]], [ctx(row)])
    with pytest.raises(ValueError, match="Rebuild the dataset"):  # two user turns: not a row this generator wrote
        env.reset([[{"role": "user", "content": row["prompt"]}, {"role": "user", "content": "x"}]], [ctx(row)])


def test_yaml_kwargs_reach_the_environment(isolated_registry):
    register()
    env = build_environment(ENV_NAME, {**ENV_CONFIG, "max_turns": 4, "max_tool_calls_per_turn": 3})
    assert isinstance(env, ShopEnvironment) and env.max_turns == 4 and env.max_tool_calls_per_turn == 3
    assert build_environment(ENV_NAME, dict(ENV_CONFIG)).max_turns == ShopEnvironment.DEFAULT_MAX_TURNS
    with pytest.raises(TypeError):
        build_environment(ENV_NAME, {**ENV_CONFIG, "not_a_knob": 1})


def test_tool_schema(env):
    (tool,) = env.get_tools_schema()
    assert tool["function"]["name"] == "fetch_url"
    assert tool["function"]["parameters"]["required"] == ["url"]


def test_rollout_metrics(env):
    row = row_of("list_omits")
    _, traj = run(env, row, "PICK: %s" % row["answer"])
    m = ShopEnvironment.rollout_metrics(env, traj)
    assert m["outcome/pick_parsed"] == 1.0 and m["outcome/pick_correct"] == 1.0 and m["outcome/fetched_list"] == 1.0
    assert traj.info["slices"]["kind"] == "list_omits"
