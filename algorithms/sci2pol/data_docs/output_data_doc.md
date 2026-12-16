# Output data

Each run writes under `io_data/output_data/run-<YYYYMMDD-HHMMSS>/`.

## `sci2pol_corpus.jsonl`

Minimum fields:

| Field | Description |
|-------|-------------|
| `id` | Adjusted pair id (e.g. `cand_…__short`) |
| `paper_id` | Scientific paper id |
| `paper_text` | Paper (or remaining-policy proxy) text used for polishing |
| `draft_brief` | Pre-polish policy / summary text |
| `polished_brief` | Four-section revised brief |
| `pair_kind` | `short_policy` \| `summary_with_paper` \| `summary_with_remaining` |

With `--include-extra-fields`: `model`, `generated_at`, `coarse_scores`, `fine_scores`, `source_candidate_id`, `policy_id`, `paper_title`.

## `completion.jsonl`

| Field | Description |
|-------|-------------|
| `prompt` | Instruction + scientific paper text |
| `completion` | Polished policy brief |

## `run.log`

Stage-level progress, counts, verdicts, and errors. With `--print-llm-io`, also full prompts/responses.
