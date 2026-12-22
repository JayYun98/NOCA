# Recommended model configurations

NOCA selects these settings automatically for recognized model IDs. If you use
the managed CLI, keep selecting your model as usual. These optional TOML files
show the settings for a standalone `noca-agent` deployment.

| Model | What the example enables |
| --- | --- |
| [GLM 5.3 Flash](glm-5.3-flash.toml) | Omit regexes from tool schemas. |
| [Kimi K3.1 Pro](kimi-k3.1-pro.toml) | Omit regexes from tool schemas. |
| [DeepSeek V4.1 Flash 1214](deepseek-v4.1-flash-1214.toml) | Omit regexes from tool schemas. |
| [Qwen3.6 35B A3B](qwen3.6-35b-a3b.toml) | Use a 0–1000 screenshot grid and one action object with an `action` selector. |
| [Qwen4 35B A3B](qwen4-35b-a3b.toml) | Use one action object with an `action` selector, including for NVFP4. |
| [Gemma 4 31B IT](gemma-4-31b-it.toml) | Use a 0–1000 screenshot grid, including for NVFP4. |
| [Nemotron 3.5 Super VL](nemotron-3.5-super-vl.toml) | Use a 0–1000 screenshot grid and disable parallel tool calls. |

All seven examples enable a stricter schema for new plan steps. They also let
NOCA decode JSON strings in tool fields that require arrays or objects.

[Qwen3.5 35B A3B](qwen3.5-35b-a3b.toml) uses a 0–1000 grid for screenshot
targets and zoom. It keeps the standard planner and action schemas initially.

[Qwen3.6 27B](qwen3.6-27b.toml) uses the same 0–1000 screenshot grid as
Qwen3.6 35B A3B and keeps the standard planner and action schemas initially.
Both releases get guidance to verify a desktop change without repeating it.

[Inkling 2 Mini](inkling-2-mini.toml) requires a description and profile
for each new plan step. Its desktop tools and pixel coordinates stay unchanged.

[DeepSeek V4.1 Flash 1017](deepseek-v4.1-flash-1017.toml) illustrates the
family defaults. It enables JSON argument repair and keeps the original planner
and tool schemas. NOCA can retry without regexes if the endpoint rejects them.

## Use an example

For a new task, copy one file and replace `model`, `base_url` and
`services.base_host` with values for your endpoint and target. Supply a key
through `NOCA_AGENT_MODELS__DEFAULT__API_KEY` if required. Check the file offline
with `noca-agent --config path/to/model.toml config --check`.

If your endpoint uses an alias, keep it in `model`. For example, when
`model = "team/assistant"` routes to Qwen4, set
`profile_model = "local:qwen/qwen4-35b-a3b"` in the same entry so the agent can
apply the release's automatic retries.

If you already have a configuration, copy only the relevant settings into
the matching model entry. The agent reads a single file. Explicit settings
stay in effect if you switch models, so remove them when changing releases.
See [model settings and automatic behavior](../../docs/configuration.md#open-weight-models)
for aliases, retries and endpoint-specific defaults.

## Verify a recommendation

From the `agent` directory, run
`uv run --frozen --extra test python -m pytest tests/test_compatibility.py tests/test_controls.py -k recommended`.
These offline tests compare each example with automatic selection, then check
that a simulated click waits for approval and runs once at the expected
coordinates after resume. Use a live endpoint to confirm provider support
before recommending settings for a new release.
