# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 snapshot of documents |
| `similarity_graph.json` | Top-`k` bag-of-words neighbors |
| `similarity_sequence.jsonl` | Greedy retrieval order |
| `batches.jsonl` | Sequence split by `batch_size` |
| `pair_ppl.jsonl` | Pairwise chunked perplexity in both orders |
| `dependency_edges.jsonl` | Directed precede / follow edges |
| `reordered_batches.jsonl` | Cycle-pruned edges and reordered ids |
| `final.jsonl` | Packed long-context rows |
| `run_summary.json` | Document, batch, context, and knob counts |
| `run.log` | Stage logs |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `context_id` | string | `b{batch_id}-c{index}` |
| `batch_id` | int | Source batch |
| `doc_ids` | string[] | Documents packed into this context, in reordered sequence |
| `text` | string | Documents joined by blank lines |
| `n_tokens` | int | Token count under the package tokenizer |
