# Config

Files: `io_data/config/quick.yaml`, `io_data/config/wiki100k.yaml`

All keys are required. Paths are resolved relative to the config file directory unless absolute. Output basenames are placed under a new `output_dir/run-<timestamp>/` each run.

| Key | Type | Meaning |
|-----|------|---------|
| `corpus` | path | Input JSONL documents |
| `output_dir` | path | Parent directory for per-run output folders |
| `bridge_output` | filename | Bridge questions JSONL basename |
| `comparison_output` | filename | Comparison questions JSONL basename |
| `run_log` | filename | Run log basename |
| `prompt_entity_extraction` | str | `entity_extraction` (`prompts/entity_extraction.md`) |
| `prompt_sub_question` | str | `sub_question` |
| `prompt_multi_hop_synthesis` | str | `multi_hop_synthesis` |
| `prompt_bridge_polisher` | str | `bridge_polisher` |
| `prompt_compare_entity_extraction` | str | `compare_entity_extraction` |
| `prompt_compare_entity_filter` | str | `compare_entity_filter` |
| `prompt_compare_query_generator` | str | `compare_query_generator` |
| `prompt_compare_question_builder` | str | `compare_question_builder` |
| `prompt_comparison_polisher` | str | `comparison_polisher` |
| `bridge_count` | int | Target bridge questions (≥0) |
| `comparison_count` | int | Target comparison questions (≥0) |
| `max_attempts_multiplier` | int | Attempts = count × this |
| `min_doc_chars` | int | Minimum source doc length |
| `retrieval_topk` | int | Docs returned after retrieval |
| `retrieval_candidate_multiplier` | int | MMR candidate pool = topk × this |
| `retriever_type` | str | `standard` \| `diverse` \| `rerank` |
| `retrieval_backend` | str | `tfidf` \| `dense` |
| `embedding_model` | str | HF model id for dense encode (`none` if tfidf) |
| `faiss_index` | path/none | FAISS IndexFlatIP path |
| `faiss_ids` | path/none | JSONL id map aligned to FAISS rows |
| `faiss_embeddings` | path/none | Optional `.npy` embedding matrix for MMR |
| `encode_batch_size` | int | Batch size used by index builder |
| `encode_max_chars` | int | Truncate docs/queries before encode |
| `encode_device` | str | `auto` \| `cpu` \| `cuda` \| `mps` |
| `lambda1` / `lambda2` / `lambda3` | float | MMR weights (normalized at runtime) |
| `entity_threshold` | int | Min concreteness (1–5) |
| `attribute_threshold` | int | Min comparability (1–5) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature (paper 0) |
| `max_tokens` | int | LLM max tokens |
| `top_p` | float | Nucleus sampling |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Reserved (pipeline is sequential) |
| `random_seed` | int/null | RNG seed; null = auto |
| `max_llm_retries` | int | Per-stage LLM parse retries |
