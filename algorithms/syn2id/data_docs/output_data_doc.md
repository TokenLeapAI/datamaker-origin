# Output data

All artifacts for a run live under `io_data/output_data/run-<timestamp>/`.

## `identifiers.jsonl`

| Field | Minimum | Type | Notes |
|-------|---------|------|-------|
| `chunk_id` | yes | string | `{doc_id}::c{index}` |
| `doc_id` | yes | string | Source document |
| `identifier` | yes | string | Joined keywords + `#chunk_id` |
| `keywords` | yes | list[str] | Parsed dash-list keywords |
| `model` | extra | string | |
| `generated_at` | extra | string | ISO-8601 UTC |
| `chunk_text` | extra | string | |

## `sft_data.jsonl`

Interleaved Context2ID + Query2ID rows.

| Field | Minimum | Type | Notes |
|-------|---------|------|-------|
| `row_index` | yes | int | Position in interleaved SFT list (resume key; keeps Context2ID upsamples) |
| `input` | yes | string | Chunk text or synthetic query |
| `output` | yes | string | Semantic identifier |
| `data_type` | yes | string | `context2id` or `query2id` |
| `query_type` | yes | string\|null | `chunk` / `sentence` / `constraints` / null |
| `doc_id` | yes | string | |
| `chunk_id` | yes | string | |
| `model` | extra | string | |
| `generated_at` | extra | string | |
| `identifier_keywords` | extra | list[str] | |

## `preference_pairs.jsonl`

May be empty if every preference query ranks its positive at #1 (paper skip rule).

| Field | Minimum | Type | Notes |
|-------|---------|------|-------|
| `query` | yes | string | Difficult synthetic query |
| `answer` | yes | string | Short phrase answer |
| `positive_id` | yes | string | Gold chunk id |
| `negative_id` | yes | string | Hard negative chunk id |
| `positive_rank` | yes | int | 1-based rank of positive |
| `negative_rank` | yes | int | 1-based rank of negative (< positive) |
| `model` | extra | string | |
| `generated_at` | extra | string | |
| `positive_identifier` | extra | string | |
| `negative_identifier` | extra | string | |

## `run.log`

Timestamped stage logs for the run (always written).
