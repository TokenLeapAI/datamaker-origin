# Output data

Each run creates `io_data/output_data/run-<YYYYMMDD-HHMMSS>/` containing `run.log` plus:

| Pipeline | Files |
|----------|-------|
| kb_qa | `chunks.jsonl`, `cleaned.jsonl`, `qa.jsonl`, `alpaca.jsonl` |
| text_sft | `sft.jsonl` |
| reasoning | `enhanced.jsonl` |
| text2sql | `text2sql.jsonl` |
| agentic_rag | `agentic_qa.jsonl` |

Records include an `id`. Re-running against the same output file resumes by skipping existing ids (within that run dir; a new run always gets a new timestamped directory).
