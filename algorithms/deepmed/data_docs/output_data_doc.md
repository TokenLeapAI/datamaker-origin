# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` / `loaded_pages.jsonl` / `loaded_qa.jsonl` | Stage 1 snapshots |
| `entity_summaries.jsonl` | Entity summaries and related names |
| `chains.jsonl` | Multi-hop entity paths and relations |
| `obfuscated.jsonl` | Per-entity anonymized descriptions |
| `synth_raw.jsonl` | Generated multi-hop questions |
| `quality_decisions.jsonl` | Soundness and leak checks |
| `passk_decisions.jsonl` | Trial outcomes and keep flags |
| `synth_kept.jsonl` | Synthetic questions that passed pass@k |
| `hard_decisions.jsonl` | Existing-QA free / tool accuracies |
| `hard_kept.jsonl` | Hard existing questions |
| `trajectories.jsonl` | One search-backed answer attempt per `synth_kept` item |
| `final.jsonl` | ASFT rows plus hard ARL rows |
| `run_summary.json` | Counts, hop length, trials, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Synthetic id or existing QA id |
| `split` | string | `asft` or `arl_hard` |
| `question` / `answer` | string | Item text |
| `chain` | string[] | Present on synthetic ASFT rows |
| `trajectory` | object | Present only when a correct search trajectory was kept |
| `model` / `generated_at` | string | Provenance |

If pass@k keeps no synthetic items, fallback ASFT rows omit `trajectory`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `chains` / `quality_kept` / `synth_kept` / `hard_kept` / `final` | int | Stage counts |
| `hop_length` / `n_trials` | int | Chain length and trial count |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
