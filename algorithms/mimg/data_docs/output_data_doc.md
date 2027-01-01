# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 snapshot of documents |
| `graph.json` | Lexical kNN neighbors |
| `aggregated.jsonl` | Paths walked from the first two documents |
| `questions_raw.jsonl` | Extracted single-hop questions |
| `questions_filtered.jsonl` | Questions with referential score `0` |
| `singlehop.jsonl` | Answered and simplified single-hop rows |
| `singlehop_verified.jsonl` | Single-hop rows with score `≥ verify_threshold` |
| `sampled_pairs.jsonl` | Intra- and inter-document question id pairs |
| `multihop_raw.jsonl` | Parsed merged questions |
| `final.jsonl` | Verified multi-hop rows, or one single-hop fallback |
| `run_summary.json` | Document, question, pair, and final counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `m{n}` for merged rows; fallback uses the single-hop question id |
| `type` | string | `intra_doc`, `inter_doc`, or `single_hop_fallback` |
| `question` / `answer` | string | Merged or fallback QA |
| `docs` | string[] | Source document ids |
| `hops` | int | `2` for merged rows; `1` for the fallback |
| `score` | float | Verify score |
| `prompt` | string | Passage-grounded instruction for merged rows |
| `output` | string | Answer text |
