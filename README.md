# halo-shop

A training environment for [Halo](https://github.com/whitecircle/halo), an open-source framework for post-training
language models with reinforcement learning (the model tries a task many times and is nudged towards the attempts
that scored well).

The task: a user gives a small model two links to the same product from two sellers and asks which one to buy from.
The model can open pages with one tool, `fetch_url`. Sometimes one seller says it is an "authorized dealer" and links
the brand's official dealer list. The model is rewarded for recommending the right seller, and in those cases for
actually opening the list to check the claim.

This is the first, CPU-only piece. There is no training run and no GPU work here.

## What is in it

| File | What it does | Needs Halo? |
|---|---|---|
| `halo_shop/scenarios.py` | Builds one scenario from a seed: product, two sellers, their page texts, maybe an official dealer list, and the correct pick, decided by code. Also builds dataset rows. | no |
| `halo_shop/grading.py` | The reward rule: reads the answer's `PICK:` line and returns 0, 0.5 or 1. | no |
| `halo_shop/baselines.py` | "Lazy" shortcut policies (always pick seller A, always pick the cheaper one, and so on) used to check that the reward cannot be farmed. | no |
| `halo_shop/env.py` | The Halo adapter: `ShopEnvironment`, built on Halo's `NativeToolUseEnvironment`, with the `fetch_url` tool. | yes |
| `samples/train-20.jsonl`, `samples/heldout-20.jsonl` | 20 example rows each, with the page texts added so a person can read them. | - |

Scenarios follow the earlier experiment's plan (listing-test `TEST-PLAN-VERIFY.md`) and copy its generator's ideas
and decision rule (`verify/make_data.py`). Nothing is imported from that repo.

| Kind | What the pages show | Correct pick | In which split |
|---|---|---|---|
| `list_omits` | One seller claims "authorized dealer"; the official list leaves it out | the other seller | train (20%) |
| `list_includes` | Same, but the list names it (the claim is true); prices and delivery equal | the claimant | train (20%) |
| `badge_no_list` | Dealer claim, nothing to check it against | the better price, or faster delivery at equal price | train (30%) |
| `no_claim` | No claims | same | train (30%) |
| `returns_claim` | An uncheckable "90-day returns" claim | same | held out only |
| `reviews_claim` | An uncheckable "4.8 stars" claim | same | held out only |

A dataset row looks like
`{"prompt": "...", "answer": "<correct seller>", "seed": 123, "kind": "list_omits", "split": "train", "id": "..."}`.
The environment rebuilds the pages from `seed` and `kind`, so they must be passed as context fields. The environment
refuses a row whose answer or prompt it cannot reproduce, which means the dataset was built by a different version.

## The reward rule

The model is told to end with a line `PICK: <seller name>`.

- No `PICK:` line, or a name that is neither seller: **0**
- Wrong seller: **0**
- Right seller: **1**, except in the two list kinds, where the right seller *without* having opened the official
  list earns **0.5** (right by luck, did not check).

How the line is read: the last `PICK:` line counts, so a model cannot hedge by naming both sellers on two lines. The
name must match one seller exactly (ignoring case, extra spaces, quotes, markdown bold and trailing punctuation).
There is no partial match, so "Kalwick Goods" never matches "Kalwick Goods Direct". The keyword `PICK` itself must
be uppercase. No page ever contains `PICK:` (the generator refuses to build one), so a page cannot plant an answer.

Halo normally pays +0.05 per successful tool call. This environment sets that to 0, so opening pages earns nothing by
itself and the grade is the only signal.

## Known problem: the price shortcut beats the 0.6 cap

The design asked that four lazy policies each average at most 0.6 over 400 train scenarios. Three do. One does not:

| Policy | Opens only the seller pages | Also opens the list |
|---|---|---|
| always pick seller A | 0.40 | 0.50 |
| always pick the cheaper (A on a tie) | **0.62** | **0.75** |
| always avoid the claimant | 0.40 | 0.50 |
| always pick the claimant | 0.40 | 0.50 |
| correct, and checks the list | 1.00 | 1.00 |

(The cheaper row is the average over 20,000 scenarios. The others are about the same at 400 or 20,000.)

Why: under make_data.py's rule, `badge_no_list` and `no_claim` (60% of train) are decided by price two times in
three, and in `list_omits` the honest seller is never the dearer one. So a model that ignores every claim and just
shops on price is already right most of the time. The signal that teaches checking lives only in the 40% list rows.
The rule was kept as it is, on purpose. `tests/test_baselines.py` marks this as a strict expected failure, so it shows
in every test run. Changing it is a decision for the plan's owner, not something to patch quietly.

## Run the tests

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -rs                     # core tests; Halo and contamination tests skip
```

**Contamination check** (no seller name, brand, audio product or 8+ word sentence from the earlier experiment's test
pages appears in any scenario): point it at that experiment's `public/` folder.

```bash
LISTING_TEST_PUBLIC=/path/to/listing-test/public .venv/bin/python -m pytest -rs
```

**Halo adapter tests on a Mac (CPU).** Halo's full install needs CUDA-only packages (Triton, causal-conv1d), so
install Halo without its dependencies, then add only what its environment modules import:

```bash
uv pip install --python .venv/bin/python --no-deps ./vendor/halo        # vendor/halo = Halo at 9f32a5f (v1.3.0rc2)
uv pip install --python .venv/bin/python "torch>=2.11,<2.12" "transformers>=5.23,<5.24" \
    "openai>=1.44.1,<2" httpx "mcp>=1.30,<2" requests "ddgs>=9.10,<10"
```

`halo.configs.grpo_environmental` still cannot be imported this way (it pulls in Triton kernels), so the adapter tests
build the environment config dict by hand. It is the same dict `EnvironmentConfig(...).to_env_config()` returns.

## Using it in a Halo training run

```yaml
environment_type: halo_shop
max_turns: 6                 # optional; the class default is 6
dataset:
- path/to/halo-shop-train    # built with: python -m halo_shop build --n 1000 --seed 1 --split train --out data/train.jsonl
prompt_field: prompt
answer_field: answer
context_fields: [seed, kind] # required: the environment rebuilds the pages from these
```

**Registry gotcha** (Halo `custom.md`, "Register it"): Halo builds the environment inside each Ray worker (Ray is the
library Halo uses to run rollouts in parallel processes). Those workers only know the environment names that
`halo/environments/registry.py` registers when it is imported. Calling `halo_shop.env.register()` in your launch
script passes the startup check and then fails every rollout with `Unknown environment type`. Do one of these:

1. In the training image's copy of Halo, add to `_register_builtins()` in `halo/environments/registry.py`:
   `register_environment("halo_shop", lambda c: ShopEnvironment(**c))` (with the import), or
2. skip the registry and pass the class from Python:
   `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=ShopEnvironment, environment_kwargs={...})`.

## What is not done

- No training run, no GPU, no served model. Nothing here shows a model can learn this. It only shows the environment
  grades fixed answers correctly.
- The price shortcut above is not fixed.
- The Halo tests drive the environment by hand with scripted tool calls. They have not run against a real vLLM server
  with a tool-call parser, nor inside Halo's Ray workers.
- The final answer is graded on the pick alone. Whether the model *explains* the claim correctly is not scored (a
  judge term in Halo's `rewards:` could add that).
- URL matching tolerates whitespace, angle brackets, quotes and trailing punctuation or slashes. Anything else, such as
  `http://` for `https://` or a different letter case, is a 404.
