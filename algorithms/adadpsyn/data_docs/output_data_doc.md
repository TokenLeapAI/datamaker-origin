# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `private.jsonl` | Stage 1 snapshot of the loaded private docs |
| `subsets.jsonl` | Per-subset ids and 1-D label-index mean |
| `dp_stats.json` | Noisy center, radius, covered subset means, label list |
| `kept.jsonl` | Synthetic ICL demos |
| `icl_prompt.txt` | Concatenated `Text:` / `Label:` demo block |
| `run_summary.json` | Counts, target label, `noise_sigma` |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `subsets.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `subset` | int | 0-based subset index |
| `ids` | list[string] | Sampled document ids |
| `mean` | float | Mean of label indices in the subset |

## `dp_stats.json`

| Field | Type | Description |
|-------|------|-------------|
| `center` | float | Mean of subset means plus Gaussian noise |
| `radius` | float | Radius after iterative shrink / expand |
| `covered` | list[float] | Subset means inside the final radius |
| `labels` | list[string] | Sorted unique labels |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `s1` … `s{n_synthetic}` |
| `text` | string | Synthetic example text |
| `label` | string | Parsed label, else the DP target label |

## `icl_prompt.txt`

Plain text, one demo per pair of lines:

```text
Text: <kept text>
Label: <kept label>
```

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `private` | int | Number of private docs |
| `synthetic` | int | Number of kept synthetic rows |
| `target_label` | string | Label closest to the noisy center |
| `noise_sigma` | float | Config noise scale |
