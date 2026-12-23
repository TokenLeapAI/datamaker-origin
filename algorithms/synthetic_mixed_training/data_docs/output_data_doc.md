# Output data

## Intermediate

### `qa_pairs.jsonl`

| Field | Description |
|-------|-------------|
| `source_id` | Source document id |
| `pair_index` | Index within the document |
| `question` | Parsed question |
| `draft_answer` | Parsed answer from Table 6 generation |
| `doc_name` / `company` / `author` | Metadata copies |
| `model` / `generated_at` | Provenance |

### `qa_responses.jsonl`

Same keys as pairs, plus `response` (explained answer text).

### `ar_strategies.jsonl`

| Field | Description |
|-------|-------------|
| `source_id` | Source document id |
| `strategy_index` | Index within the document |
| `strategy` | Learning strategy text |
| `doc_name` / `company` / `author` | Metadata copies |
| `model` / `generated_at` | Provenance |

### `focal_ar_docs.jsonl`

| Field | Description |
|-------|-------------|
| `source_id` | Source document id |
| `strategy_index` / `query_index` | Pairing indices |
| `strategy` | Strategy used |
| `query` | Focal question |
| `synthetic_document` | Rewritten document text |
| `doc_name` / `company` / `author` | Metadata copies |
| `model` / `generated_at` | Provenance |

## Final: `mixed_training.jsonl`

**Minimum schema**

| Field | Description |
|-------|-------------|
| `id` | Stable row id |
| `kind` | `qa` \| `focal_ar` \| `replay` \| `packed` |
| `text` | Training text (metadata-formatted for QA / Focal AR) |

**Extra fields (`--include-extra-fields`)**

`source_id`, `question`, `strategy`, `query`, `doc_name`, `company`, `author`, `model`, `generated_at` when applicable.

## Logs

Each sample writes under `io_data/output_data/<sample>/`. Run logs are timestamped as `run-<YYYYMMDD-HHMMSS>.log` next to that sample’s JSONL files.
