# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input docs |
| `rule_kept.jsonl` | Docs that pass the word / keyword rule filter (`rule_reason` added) |
| `rule_dropped.jsonl` | Docs that fail the rule filter (`rule_reason` added) |
| `labeled.jsonl` | Rule-kept docs plus `is_tutorial` and `label_raw` |
| `standardized.jsonl` | Structured tutorials parsed from the LLM |
| `trajectories_raw.jsonl` | Standardized rows plus simulated replay steps |
| `kept.jsonl` | Trajectories with `eval_success` true |
| `filtered.jsonl` | Trajectories whose eval did not succeed |
| `run_summary.json` | Stage counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `rule_kept.jsonl` / `rule_dropped.jsonl`

Input fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `rule_reason` | string | `ok:words=…,keywords=…` or `too_short:N` / `too_long:N` / `few_keywords:N` |

## `labeled.jsonl`

Rule-kept fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `is_tutorial` | bool/null | Parsed YES/NO (`null` if unparseable) |
| `label_raw` | string | First 200 characters of the LLM reply |

## `standardized.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source document id |
| `platform` | string | Parsed platform (default `web`) |
| `task` | string | Short task description |
| `prerequisites` | list | Prerequisite strings |
| `steps` | list | Ordered instruction strings |
| `outcome` | string | Expected outcome |
| `source_text` | string | Original tutorial text |

## `trajectories_raw.jsonl`

Standardized fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `trajectory_steps` | list | Replay steps (`thought`, `observation`, `action` as returned by the LLM) |
| `completed_flag` | bool | Parsed `completed` (default `true`) |

## `kept.jsonl` / `filtered.jsonl`

Trajectory fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `eval_success` | bool/null | Parsed evaluator success |
| `eval_raw` | string | First 400 characters of the evaluator reply |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `rule_kept` | int | Rule-filter keeps |
| `tutorials` | int | Labeled tutorials |
| `standardized` | int | Successfully standardized tutorials |
| `trajectories` | int | Successful replay parses |
| `kept` | int | Eval keeps |
| `filtered` | int | Eval rejects |
| `model` | string | Config model id |
| `artifacts` | object | Output filename map |
