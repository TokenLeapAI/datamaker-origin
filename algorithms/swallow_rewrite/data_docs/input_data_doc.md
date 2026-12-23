# Input data

## `code_docs.jsonl`

One JSON object per line. `run.py` reads the first `max_code` rows.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable snippet id |
| `text` | string | yes | Python source (`{code}` in SGCR / SCOR prompts) |
| `domain` | string | no | Fixture tag (`code`); not copied to outputs |

Quick fixture: `fib_ok` (valid Fibonacci), `syntax_bad` (invalid `def`), `add_simple` (valid add).

## `math_docs.jsonl`

One JSON object per line. `run.py` reads the first `max_math` rows.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Noisy math web text (`{document}` in the math prompt) |
| `domain` | string | no | Fixture tag (`math`); not copied to outputs |

Quick fixture: `sum_boilerplate` (forum chrome around a sum problem) and `frac_incomplete` (short fraction Q&A).

## `decontam_refs.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | no | Reference id (unused by the Jaccard check) |
| `text` | string | yes | Eval item text compared by token Jaccard |

Quick fixture: a HumanEval-style function signature and a GSM8K-style sentence.
