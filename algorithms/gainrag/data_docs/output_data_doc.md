# Output: gain signals + selector training rows

Written under `output_dir/run-<timestamp>/`.

## `gain_signals.jsonl`

Filtered Algorithm-1 records (best-passage EM pass).

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Source id |
| `question` | string | Query |
| `answers` | list[string] | Gold answers |
| `prompt_standard` | string | No-retrieval instruction prompt |
| `passages` | list[object] | Retrieved + pseudo; each has `PPL_CD`, `EM_with_retrieval`, `F1_with_retrieval`, `generated_answer`, `is_pseudo`, … |
| `EM_without_retrieval` | int | 0/1 for baseline generation |
| `F1_without_retrieval` | float | Baseline F1 |
| `answer_without_retrieval` | string | Baseline generation |
| `model` / `generated_at` / `alpha` / `task` | … | Provenance |

## `selector_train.jsonl`

Selector KD format (repo `data2selector.py`). Passages sorted by ascending `PPL_CD`; scores are \(-\log(\mathrm{PPL}_{CD}+1)\).

### Minimum fields

| Field | Type | Notes |
|-------|------|-------|
| `query` | string | Question |
| `pos` | list[string] | Best passage text (`title\\ntext`) |
| `neg` | list[string] | Remaining passages |
| `pos_scores` | list[float] | Soft label for `pos` |
| `neg_scores` | list[float] | Soft labels for `neg` |
| `prompt` | string | Fixed Yes/No utility prompt |

### Extra fields (`--include-extra-fields`)

| Field | Type | Notes |
|-------|------|-------|
| `model` | string | Generator model id |
| `generated_at` | string | UTC ISO timestamp |
| `answers` | list[string] | Gold answers |
| `id` | string | Source id |

Also written: `run.log` in the same run directory.
