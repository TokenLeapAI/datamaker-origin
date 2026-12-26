# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` / `loaded_asdiv.jsonl` / `loaded_targets.jsonl` | Stage 1 snapshots |
| `asdiv_solutions.jsonl` | ASDIV items after solution fill-in |
| `solution_quality.jsonl` | Yes/no solution checks and optional rewrites |
| `asdiv_curated.jsonl` | ASDIV items that kept a usable solution |
| `standard_checks.jsonl` | Standards yes/no decisions |
| `generated_raw.jsonl` | Per-target generation attempts |
| `format_kept.jsonl` / `format_dropped.jsonl` | Parse / duplicate filter |
| `dedup_kept.jsonl` / `dedup_dropped.jsonl` | Seed and intra-batch question dedup |
| `judge_scores.jsonl` | MaC verdicts, including retries and the interest item |
| `interest_raw.jsonl` | Interest-customized generations |
| `final.jsonl` | Labeled ASDIV rows plus MaC synthetic rows |
| `run_summary.json` | Counts, model, interest, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

The runner returns 0 even if `final.jsonl` is empty.

## `asdiv_solutions.jsonl`

ASDIV fields plus `solution_source`: `provided`, `generated`, or `failed`. Generated rows may include `solution_raw`.

## `generated_raw.jsonl` / `format_kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `grade` / `standard` / `math_topic` | mixed | Copied from the target |
| `raw` | string | Generator response |
| `reason` | string | `ok`, `format`, or `duplicate` |
| `attempt` | int | Successful or last attempt number |
| `question` / `solution` | string | Present after a successful parse |

## `judge_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Item id, including `_interest` and retry rows that reuse the original id |
| `mac` | bool | Meets-All-Criteria stand-in |
| `raw` / `reason` | string | Judge response |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | ASDIV, target, or `{target}_interest` id |
| `source` | string | `asdiv` or `synthetic` |
| `grade` / `standard` / `math_topic` | mixed | Curriculum labels |
| `question` / `solution` | string | MWP text |
| `mac` | bool | Always `true` on exported rows. ASDIV rows get this flag after the standards check; synthetic rows get it after a MaC pass |
| `interest` | string | Present on synthetic rows; empty unless customized |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_seeds` / `n_asdiv` / `n_asdiv_labeled` / `n_generated` / `n_mac` / `n_final` | int | Stage counts |
| `model` | string | Model id |
| `interest` | string | Interest used, or empty |
| `artifacts` | string[] | Artifact filenames listed by the runner |
