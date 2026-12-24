# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input texts |
| `filter_decisions.jsonl` | Per-text `multi_step`, `reason`, and raw LLM response |
| `filtered.jsonl` | Texts kept as multi-step procedures |
| `extracted.jsonl` | Workflows and OpenAI-style tools per kept text |
| `generated.jsonl` | First-pass trajectories |
| `refined.jsonl` | Refined trajectories |
| `rule_checked.jsonl` | Rule-check `rule_ok` / `reason` per refined trajectory |
| `final.jsonl` | Trajectories that passed rules and the LLM judge |
| `run_summary.json` | Loaded / filtered / final counts and model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Text id |
| `multi_step` | bool | Keep flag parsed from the filter JSON |
| `reason` | string | Filter rationale |
| `raw` | string | Raw LLM response |

## `extracted.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Text id |
| `workflows` | object[] | `{name, steps[]}` |
| `tools` | object[] | OpenAI-style `{type: function, function: {name, description, parameters}}` |

## `generated.jsonl` / `refined.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source text id |
| `system` | string | System prompt for the agent |
| `tools` | object[] | Tool schemas available in the trajectory |
| `messages` | object[] | Dialogue turns (`system` / `user` / `assistant` / `tool`) |
| `judge` | object | Present on `final.jsonl` rows: `{pass, reason}` |

Assistant turns may include `tool_calls`. Tool turns include `tool_call_id` and `content`.

## `rule_checked.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Trajectory id |
| `rule_ok` | bool | Whether schema / role / tool-name / argument checks passed |
| `reason` | string | `ok` or a drop reason such as `missing system` or `unknown tool …` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` | int | Input text count |
| `filtered` | int | Multi-step texts kept |
| `final` | int | Trajectories in `final.jsonl` |
| `model` | string | Model id |
