# Input data

## Task definition (`task_definition.json` or `task_definitions/*.json`)

Required keys:

| Field | Type | Description |
|-------|------|-------------|
| `task_name` | string | Short task id (e.g. `gsm8k`) |
| `task_description` | string | \(I_{des}\) natural-language task description |
| `input_format` | string | \(I_{input}\) expected input format (empty string if none) |
| `output_format` | string | \(I_{output}\) expected output format / instruction suffix |

Default quick-run path: `io_data/input_data/task_definition.json` (GSM8K; same content as `task_definitions/gsm8k.json`).

Paper Appendix A.5 definitions (switch via config `task_definition`):

| File | Domain |
|------|--------|
| `task_definitions/gsm8k.json` | Grade-school math word problems |
| `task_definitions/math.json` | MATH competition (domain-templated \(I_{des}\)) |
| `task_definitions/gpqa.json` | Graduate-level science QA |
| `task_definitions/logiqa.json` | Logical reading comprehension |
| `task_definitions/medqa.json` | USMLE-style medical QA |
| `task_definitions/mednli.json` | Clinical NLI |
| `task_definitions/cqa.json` | Consumer-contract yes/no QA |
| `task_definitions/cfa.json` | CFA finance multiple choice |

Example config override:

```yaml
task_definition: ../input_data/task_definitions/logiqa.json
demo_examples: null
```

Note: pass-rate scoring in this repo still uses GSM8K-style `####` answer extraction unless you add a task-specific comparator.

## Demo examples (`demo_examples.jsonl`, optional)

Config may set `demo_examples: null` to skip demos / pattern summary.

| Field | Type | Description |
|-------|------|-------------|
| `input` | string | Example problem |
| `output` | string | Example solution (GSM8K fixture ends with `#### N`) |

Fixture: one Natalia / clips example from the upstream README.

## Passages (`passages_dir/*.jsonl`)

Each line is a JSON object. Prefer a `text` field; otherwise all values are joined.

Fixture: `io_data/input_data/passages/wiki_mini.jsonl` (6 short arithmetic/domain snippets).
