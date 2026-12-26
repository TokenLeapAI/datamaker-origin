# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input pages |
| `refined_raw.jsonl` | Pages with non-empty deletion-only refinements |
| `refined_dropped.jsonl` | Empty / low-quality refinements |
| `alignment.jsonl` | Longest-match segments and Aligned / Adjusted / Unaligned cases |
| `aligned.jsonl` | Aligned and Adjusted survivors |
| `unaligned.jsonl` | Pages discarded by alignment |
| `bio_labels.jsonl` | Whitespace tokens, BIO labels, and kept character spans |
| `viterbi.jsonl` | Viterbi labels and reconstructed curated text |
| `final.jsonl` | Curated documents after dropping `O` tokens |
| `run_summary.json` | Counts, alignment knobs, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `refined_raw.jsonl` / `refined_dropped.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `url` / `text` | mixed | Source page |
| `refinement_reason` | string | LLM rationale |
| `refined_text` | string | Deletion-only main content; empty on dropped rows |
| `raw_response` | string | Full LLM response |
| `drop_reason` | string | Present on dropped rows (`empty_or_low_quality`) |

## `alignment.jsonl`

Refined fields plus `matches`, `alignment_case` (`aligned`, `adjusted`, or `unaligned`), `adjusted_text`, and `adjusted_matches`. Matches are `[source_start, source_end, target_start, target_end]` with exclusive ends.

## `bio_labels.jsonl`

Alignment fields plus `tokens`, `labels` (`B` / `I` / `O`), and `kept_spans`.

## `viterbi.jsonl`

BIO fields plus `viterbi_labels` and `curated_text`.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `url` | mixed | Page identity |
| `text` | string | Curated document after dropping `O` tokens |
| `tokens` / `labels` | string[] | Source-page whitespace tokens and Viterbi `B` / `I` / `O` labels. `text` is the curated document after dropping `O` tokens |
| `alignment_case` | string | Alignment case |
| `model` | string | Model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `refined` / `dropped_refine` / `aligned` / `unaligned` / `final` | int | Stage counts |
| `l_min` / `delta_max` | int | Alignment knobs |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
