# Output data

## DOCX / PDF parse runs (`parse-<timestamp>/`)

Written by `parse_docx.py` or `parse_pdf.py`.

### `documents.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Filename stem |
| `text` | string | DOCX: Mammoth → markdownify Markdown. PDF: pypdf or MinerU text / Markdown |
| `source_path` | string | Absolute path to the source `.docx` / `.pdf` |
| `backend` | string | PDF only: `pypdf` or `mineru` |
| `extract_mode` | string | PDF only: `text` or `markdown` |
| `mineru_tier` | string | PDF only when `backend=mineru`: `basic` or `flash` |
| `page_count` | int | PDF only |

### `markdown/{id}.md` (when `write_markdown: true`)

Same body as `text`, one file per document.

### `html/{id}.html` (when `write_html: true`, DOCX only)

Raw Mammoth HTML before markdownify.

### `run.log`

Convert counts + warnings.

## Synthesis runs (`run-<timestamp>/`)

Each synthesis run writes under `io_data/output_data/run-<timestamp>/`.

## `chunks.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `{doc_id}__chunk_{index}` |
| `doc_id` | string | Source document |
| `index` | int | Chunk order |
| `content` | string | Chunk text |
| `size` | int | Character length |

## `ga_pairs.jsonl` (persona mode only)

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `{doc_id}__ga_{index}` |
| `doc_id` | string | Source document |
| `index` | int | Pair order |
| `genre_title` / `genre_description` | string | Genre persona |
| `audience_title` / `audience_description` | string | Audience persona |

## `qa.jsonl`

Minimum fields:

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Stable resume key |
| `doc_id` | string | Source document |
| `chunk_id` | string | Source chunk |
| `question` | string | Possibly mark-dropout applied |
| `answer` | string | Knowledge-enhanced answer |
| `synthesis_mode` | string | `naive` or `persona` |

Optional: `ga_pair_id`, `genre_title`, `audience_title`, `question_index`, `cot`, `cot_source`.  
`cot_source` is `model` (native API reasoning), `synthesized`, or `optimized`.  
With `--include-extra-fields`: `model`, `generated_at`, `chunk_content`.

## `alpaca.jsonl`

`{instruction, input, output}` — `instruction`=question, `input`="", `output`=answer  
(or `<think>\n{cot}\n</think>\n{answer}` when `cot` is present).

## `sharegpt.jsonl`

`{conversations: [{from: human|gpt, value}, ...]}` — gpt `value` uses the same CoT wrapping as Alpaca `output`.

## `run.log`

Stage + LLM debug log for the run.

## Eval runs (`eval-<timestamp>/`)

### `eval_results.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Resume key |
| `question` | string | Eval question |
| `question_type` | string | `short_answer` or `open_ended` |
| `reference_answer` | string | Ground truth |
| `model_answer` | string | Answer that was judged |
| `answer_source` | string | `provided` or `generated` |
| `score` | float | `[0.0, 1.0]`, one decimal |
| `is_correct` | bool | `score >= judge_pass_threshold` |
| `reason` | string | Judge rationale |
| `judge_model` | string | Judge model id |
| `judged_at` | string | UTC ISO timestamp |
| `answer_model` | string | Present when `answer_source=generated` |

With `--include-extra-fields`: `judge_raw` (full judge model text).
