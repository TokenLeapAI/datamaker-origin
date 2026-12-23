# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `scores.jsonl` | Every input row plus k-NN scores (`soft_label`, `agree`, `credibility`, `corrected_label`) |
| `kept.jsonl` | Rows kept after per-class ranking (`decision: keep`, `final_label`) |
| `filtered.jsonl` | Rows dropped after per-class ranking (`decision: filter`) |
| `run_summary.json` | `docs`, `kept`, `filtered`, `psi` (mean credibility), `k` |
| `run.log` | Stage logs |

## `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Input row id |
| `text` | string | Input text |
| `label` | string | Observed label |
| `soft_label` | string | Majority vote of k-NN neighbor labels |
| `agree` | float | Fraction of neighbors whose label equals `label` |
| `credibility` | float | `agree` if `label == soft_label`, else `(1 - agree) * 0.2` |
| `corrected_label` | string | `soft_label` if labels disagree and `agree >= 0.5`; else `label` |

## `kept.jsonl`

All `scores.jsonl` fields, plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | Always `keep` |
| `final_label` | string | Equal to `corrected_label` |

## `filtered.jsonl`

All `scores.jsonl` fields, plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | Always `filter` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input row count |
| `kept` | int | Rows written to `kept.jsonl` |
| `filtered` | int | Rows written to `filtered.jsonl` |
| `psi` | float | Mean `credibility` over all scored rows |
| `k` | int | Neighborhood size used |
