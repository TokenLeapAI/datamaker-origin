Each run writes `io_data/output_data/run-<timestamp>/`.

- `loaded_docs.jsonl`
- `curation_decisions.jsonl`, `curated_docs.jsonl`
- `tokenized_docs.jsonl`
- `packed_sequences.jsonl`
- `utk_sequences.jsonl`
- `final.jsonl`
- `run_summary.json`, `run.log`

`final.jsonl` stores packed token lists, reconstructed text, loss masks, and chunk metadata.
