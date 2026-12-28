# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `articles.jsonl` | Loaded JSON articles plus any XML-derived articles |
| `filter_decisions.jsonl` | Per-paragraph token / textual / keep flags |
| `paragraphs.jsonl` | Kept paragraphs after the 64-token textual filter |
| `annotations_raw.jsonl` | Raw LLM annotation text plus parsed fields |
| `annotations.jsonl` | Paragraphs whose score, domain, and type parsed |
| `labeled_paragraphs.jsonl` | Annotations plus `language`, `model`, `generated_at` |
| `variants/be_base.jsonl` | All labeled paragraphs regrouped by article |
| `variants/be_educational.jsonl` | Paragraphs with `educational_score >= edu_threshold` |
| `variants/be_clinical.jsonl` | BE-Base with clinical-majority articles upsampled |
| `variants/be_clinical_case.jsonl` | BE-Base with articles that contain a clinical case upsampled |
| `variants/be_french.jsonl` | BE-Base with articles that contain French text upsampled |
| `variants/be_prefix.jsonl` | BE-Base with metadata prefixes on paragraph text |
| `variants/be_all.jsonl` | Educational filter + metadata prefix + clinical / case / French upsampling |
| `clinical_cases.jsonl` | Labeled paragraphs typed `Clinical Case` |
| `final.jsonl` | Copy of BE-All |
| `run_summary.json` | Article / paragraph / label / variant counts and model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If BE-All or the labeled set is empty, the run exits with code 1.

## Paragraph record

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{article_id}-p{index}` |
| `article_id` | string | Parent article |
| `section_title` | string | Source section label |
| `text` | string | Clean paragraph; BE-Prefix / BE-All prepend `[type=...|domain=...|edu=...|lang=...]` |
| `tokens` | int | Whitespace token count |
| `educational_score` | float | 1–5 educational score |
| `domain` | string | `Biomedical`, `Clinical`, or `Other` |
| `document_type` | string | `Clinical Case`, `Study`, `Review`, or `Other` |
| `explanation` | string | Annotator justification |
| `language` | string | `fr` or `en` |

## Article variant record

| Field | Type | Description |
|-------|------|-------------|
| `article_id` | string | Article id |
| `paragraphs` | object[] | Kept paragraph records for that article |
| `copy` | int | Present on upsampled variants; `0 .. upsample-1` for matched articles, else `0` |
