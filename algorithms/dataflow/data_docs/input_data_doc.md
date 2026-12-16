# Input data

All fixtures live under `io_data/input_data/`.

| File | Pipeline | Required fields |
|------|----------|-----------------|
| `documents.jsonl` | kb_qa | `id`, `text` |
| `corpus.jsonl` | text_sft `seed` | `id`, `raw_content` |
| `sft_input.jsonl` | text_sft `filter` | `id`, `instruction`, `output` |
| `condor_tags.json` | text_sft `condor` | `tags` (topic→domain→themes), `task_types` |
| `math_qa.jsonl` | reasoning | `id`, `instruction`; optional `golden_answer`, `source` |
| `text2sql_seed.jsonl` | text2sql | `id`, `schema`, `question`, `SQL`; optional `db_id`, `evidence` |
| `rag_docs.jsonl` | agentic_rag | `id`, `contents` |

Condor mode samples topic→domain→theme (+ optional task type) from `condor_tags.json`, unless pinned via `condor_topic` / `condor_domain` / `condor_theme` / `condor_task` in config (`null` = sample). It needs no seed corpus.
