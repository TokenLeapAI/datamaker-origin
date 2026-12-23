# Input data

## `papers.jsonl`

One mock paper per line (stand-in for metadata + MinerU processed fields).

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `uuid` | string | yes | Paper id |
| `title` | string | yes | Paper title |
| `abstract` | string | yes | Abstract text |
| `conference` | string | yes | Venue acronym (e.g. ICLR) |
| `year` | int | yes | Publication year |
| `sections` | list | no | `{title, text}` partitions for `single_text` explore |
| `tables` | list | no | `{caption, html}` tables for `single_table` explore |
| `formulas` | list | no | `{equation_text}` formulas for `single_formula` explore |
| `chunks` | list[str] | no | Mock vectorstore passages used by Actor `Retrieve` |

Quick fixture: three papers under `io_data/input_data/papers.jsonl` (`paper-react-001`, `paper-raft-002`, `paper-selfinstruct-003`).

### `sections[]`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `title` | string | no | Section heading |
| `text` | string | yes | Section body |

### `tables[]`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `caption` | string | no | Table caption |
| `html` | string | yes | HTML table markup |

### `formulas[]`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `equation_text` | string | yes | Formula source text |

## `evaluations.json`

A JSON object keyed by evaluator function name. Upstream AirQA catalog of 19 evaluation functions, injected into the Tracker prompt.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `function` | string | yes | Same as the object key |
| `description` | string | yes | What the evaluator checks |
| `parameters` | object | yes | Per-parameter `{type, required, default?, description}` |
| `use_cases` | list | yes | `{example, explanation}` illustrations |

Quick fixture: `io_data/input_data/evaluations.json` with the 19 AirQA functions.

## `eval_gold.jsonl` / `eval_pred.jsonl`

Fixtures for the separate grading CLI (`eval_run.py`).

### Gold rows

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `uuid` | string | yes | Example id shared with the pred file |
| `evaluator` | object | yes | `{eval_func, eval_kwargs}` |
| `evaluator.eval_func` | string | yes | One of the 19 catalog names |
| `evaluator.eval_kwargs` | object | yes | Arguments for that function (typically includes `gold`) |
| `answer` | any | yes for `--self-grade` | Gold answer scored against itself |
| `question` | string | no | Question text (informational) |
| `answer_format` | string | no | Answer format string |
| `tags` | list[str] | no | Bucket names for the summary table |

### Pred rows

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `uuid` | string | yes | Must match a gold uuid |
| `answer` | any | yes | Model prediction to score |
