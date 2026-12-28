# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 input snapshot |
| `filter_decisions.jsonl` | Per-doc keep flag, reason, character count |
| `filtered_docs.jsonl` | Documents that passed the length filter |
| `graph.json` | Conversational graph vertices, uniform edges, and start node |
| `chains.jsonl` | Sampled conversation id, document id, and link chain |
| `turns_raw.jsonl` | Per-step raw model output plus parsed turn fields |
| `conversations_raw.jsonl` | Assembled conversations before curation |
| `curation_decisions.jsonl` | Keep flag and drop reason |
| `final.jsonl` | Curated conversations |
| `run_summary.json` | Load / filter / chain / final counts, model, conversation length |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If no document survives filtering, or curation keeps no conversation, the run raises.

## Turn

| Field | Type | Description |
|-------|------|-------------|
| `link` | string | `L1`, `L2`, or `L3` |
| `style` | string | `layman` or `expert` |
| `question` | string | User question |
| `answer` | string | Context-grounded answer |
| `cot` | string | Short chain-of-thought from the generator |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `conversation_id` | string | `c1`, `c2`, … |
| `doc_id` | string | Source document id |
| `context` | string | Grounding passage |
| `chain` | string[] | Sampled link sequence |
| `turns` | object[] | Executed turns |
| `model` / `generated_at` | string | Provenance |

## `graph.json`

| Field | Type | Description |
|-------|------|-------------|
| `vertices` | string[] | `EMPTY`, `L1`, `L2`, `L3` |
| `edges` | object[] | `{src, dst, weight}` with uniform weights over valid transitions |
| `start` | string | `EMPTY` |
