# Output data

Each run writes `io_data/output_data/run-<timestamp>/`. Filenames come from the YAML (`kept.jsonl`, `filtered.jsonl`, `judgments.jsonl`, `run.log` in `quick.yaml`).

| File | Description |
|------|-------------|
| `kept.jsonl` | Docs that passed the blocklist, plus escalated docs the classifier kept |
| `filtered.jsonl` | Escalated docs the classifier (or fail-closed error path) removed |
| `judgments.jsonl` | Per-doc blocklist / classifier judgments, then a summary row |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does not write `run_summary.json`.

## `kept.jsonl`

Blocklist pass:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original text |
| `filter_path` | string | `blocklist_pass` |
| `keywords` | string | Comma-separated matching keywords (may be empty) |

Classifier keep (same plus `score`):

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original text |
| `filter_path` | string | `classifier_keep` |
| `score` | float | Classifier `score` (P(unsafe) in the prompt) |
| `keywords` | string | Comma-separated matching keywords |

## `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original text |
| `score` | float | Classifier score (`1.0` on classifier error) |
| `rationale` | string | Classifier rationale, or `classifier_error:<message>` |
| `keywords` | string | Comma-separated matching keywords |

## `judgments.jsonl`

Blocklist row:

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Document id |
| `stage` | string | `blocklist` |
| `escalate` | bool | True when keyword hits reached the threshold |
| `metadata` | object | `keywords` (string), `keyword_count` (int) |

Classifier row (escalated docs only):

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Document id |
| `stage` | string | `classifier` |
| `decision` | object | `should_filter`, `score`, `rationale` |
| `blocklist` | object | Same metadata as the blocklist stage |

Final summary row:

| Field | Type | Description |
|-------|------|-------------|
| `stage` | string | `summary` |
| `replacement_candidates` | list[string] | Ids kept via `classifier_keep` |
| `generated_at` | string | UTC ISO timestamp |
| `model` | string | Config `model` |
