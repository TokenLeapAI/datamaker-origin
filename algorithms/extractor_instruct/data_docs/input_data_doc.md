# Input data

## `papers.jsonl`

One mock paper per line (stand-in for metadata + MinerU processed fields).

| Field | Type | Notes |
|-------|------|-------|
| `uuid` | string | paper id |
| `title` | string | |
| `abstract` | string | |
| `conference` | string | e.g. ICLR |
| `year` | int | |
| `sections` | list | `{title, text}` for text explore |
| `tables` | list | `{caption, html}` |
| `formulas` | list | `{equation_text}` |
| `chunks` | list[str] | mock vectorstore passages |

## `evaluations.json`

Upstream AirQA catalog of 19 evaluation functions (`description`, `parameters`, `use_cases`), injected into the Tracker prompt.

## `eval_gold.jsonl` / `eval_pred.jsonl`

Fixtures for the separate grading CLI (`eval_run.py`).

**Gold** rows need at least: `uuid`, `evaluator` (`eval_func`, `eval_kwargs`), optional `tags`, and `answer` (used by `--self-grade`).

**Pred** rows need: `uuid`, `answer` (model prediction to score).
