# Input data

## Task definition (`task_definition.json`)

Required keys:

| Field | Type | Description |
|-------|------|-------------|
| `task_name` | string | Short task id (e.g. `gsm8k`) |
| `task_description` | string | \(I_{des}\) natural-language task description |
| `input_format` | string | \(I_{input}\) expected input format |
| `output_format` | string | \(I_{output}\) expected output format / instruction suffix |

Fixture: `io_data/input_data/task_definition.json` (GSM8K-style).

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
