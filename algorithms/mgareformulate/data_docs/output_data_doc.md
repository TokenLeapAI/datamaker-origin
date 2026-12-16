# Output data

Each run creates `io_data/output_data/run-<timestamp>/`.

## `mga_corpus.jsonl`

Kept reformulations, one JSON object per line. Written after the batch high-frequency line pass. A row is omitted when that pass makes the text too short or drops keyword coverage below the cutoff; that pair is appended to `rejected.jsonl` instead.

| Field | Always | Type | Notes |
|-------|--------|------|-------|
| `id` | yes | string | `{source_doc_id}-p{pair_index}` |
| `source_doc_id` | yes | string | Fixture document id |
| `source` | yes | string | Subsource, or `unknown` |
| `pair_index` | yes | int | 1-based index among parsed pairs for that document |
| `genre` | yes | string | Genre description from Prompt 3 |
| `audience` | yes | string | Audience description from Prompt 3 |
| `text` | yes | string | Reformulation after boilerplate cleaning |
| `consistency_score` | yes | int | Limited Consistency score, 1–5 |
| `keyword_coverage` | yes | float | Share of source content tokens also found in `text` |
| `consistency_analysis` | `--include-extra-fields` | string | Judger analysis |
| `model` | `--include-extra-fields` | string | Model id used for the run |
| `generated_at` | `--include-extra-fields` | string | ISO-8601 UTC |
| `reformulation_prompt` | `--include-extra-fields` | string | `reformulate_base`, `reformulate_strict`, or `reformulate_relaxed` |

The paper does not publish the Hugging Face column layout. These fields are the quick-run schema.

## `genre_audience_pairs.jsonl`

One row per parsed pair, including pairs later rejected.

| Field | Type | Notes |
|-------|------|-------|
| `source_doc_id` | string | Fixture document id |
| `pair_index` | int | 1-based |
| `genre` | string | Genre description |
| `audience` | string | Audience description |

## `rejected.jsonl`

Present when at least one pair is dropped or a rewrite/judge call fails.

| Field | Type | Notes |
|-------|------|-------|
| `source_doc_id` | string | Fixture document id |
| `pair_index` | int | 1-based. A failed genre-audience call is logged and does not write a rejected row |
| `stage` | string | `reformulate`, `quality_filter`, or `heuristic_cleaning` |
| `reason` | string | `empty_reformulation`, `unparseable_judgment`, `consistency_score`, `too_short_after_boilerplate`, or `low_keyword_coverage` |
| `genre`, `audience`, `text` | string | Present when already known |
| `consistency_score`, `consistency_analysis`, `keyword_coverage` | number / string | Present when that stage produced them |

## `run.log`

Timestamped stage log: load, genre-audience, reformulate, Limited Consistency, heuristic cleaning, and the final counts. With `--print-llm-io`, the log also contains every full prompt and response.
