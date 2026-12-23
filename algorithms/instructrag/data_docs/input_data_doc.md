# Input data

## `qa.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable question id |
| `question` | string | yes | Query (`{question}` in the rationale prompt; also the retrieval query) |
| `answer` | string | yes | Gold answer (`{answer}` in the prompt; substring-checked against the rationale) |

Quick fixture: two photosynthesis questions under `io_data/input_data/qa.jsonl`.

## `corpus.jsonl`

Retrieval passages.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Passage id (stored in `retrieved`) |
| `text` | string | yes | Passage text (shown to the LLM as `[id] text`) |

Quick fixture: three short passages under `io_data/input_data/corpus.jsonl` (`d1` chlorophyll, `d2` chloroplasts, `d3` unrelated aqueducts).
