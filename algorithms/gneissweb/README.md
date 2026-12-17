# GneissWeb (`gneissweb`)

Minimal quick-run of the GneissWeb quality-filtering recipe from
[GneissWeb: Preparing High Quality Data for LLMs at Scale](https://arxiv.org/abs/2502.14907)
(Emami Gohari et al.), aligned with IBM data-prep-kit GneissWeb notes.

From tiny web documents, this project:

1. Exact-substring dedup stand-in (long token-window fingerprint)
2. Annotates category, McAlpine-EFLAW readability, TokensPerChar, quality scores
3. Applies Ensemble Rule 5 (Table 11 thresholds)
4. Emits kept / filtered JSONL

It does **not** process FineWeb-15T or train fastText / Mixtral labelers.


## Supported tasks

- Category-aware ensemble filtering for large-scale pretraining corpora

## Prerequisites

- Python 3.10+
- PyYAML (`pip install -r requirements.txt`)
- Default quick run is LLM-free (`use_llm_quality: false`)

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

| Key | Paper / source | Quick |
|-----|----------------|-------|
| input | FineWeb-V1.1.0 | tiny `documents.jsonl` |
| φ_DCLM / φ_Cosmo | fastText | heuristic quality stand-in |
| category | WatsonNLP/fastText | keyword heuristic |
| readability | McAlpine-EFLAW | same formula |
| Rule 5 thresholds | Table 11 | mirrored in YAML |
| dedup | sharded suffix array >50 tok | first-N token window |

CLI: **`--print-llm-io`** accepted (no-op unless `use_llm_quality: true`).

## Input / output

**Input:** `documents.jsonl` (`id`, `text`).

**Output:** `run-<timestamp>/` with `annotations.jsonl`, `kept.jsonl`, `filtered.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Exit code 1 if nothing is kept.
