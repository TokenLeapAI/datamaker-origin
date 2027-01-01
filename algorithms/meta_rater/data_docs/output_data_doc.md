# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 snapshot of documents |
| `scored.jsonl` | Rule features, LLM scores, and raw rater text. Min-max `_norm` fields are computed in memory and are not written here |
| `weights.json` | Sampled Dirichlet weights and the 21 feature names |
| `proxy_runs.jsonl` | Per-vector selected ids and PRRC proxy loss |
| `regressor.json` | Ridge coefficients, including intercept |
| `optimal_weights.json` | Averaged low-loss weights and best predicted loss |
| `final.jsonl` | Kept documents with `meta_score` |
| `run_summary.json` | Document count, weight count, final count, optimal weights, model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## Feature names

`professionalism`, `readability`, `reasoning`, `cleanliness`, `unigram_entropy`, `frac_no_alph_words`, `uppercase_frac`, `mean_word_length`, `frac_chars_top_2gram`, `word_count`, `frac_chars_top_3gram`, `num_sentences`, `numerical_chars_frac`, `unique_word_frac`, `terminal_punct_frac`, `wiki_overlap`, `math_overlap`, `books_overlap`, `ad_score`, `fluency_score`, `fineweb_edu`.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `content` | string | Document text |
| `meta_score` | float | Weighted sum of min-max normalized features under the optimal weights |
