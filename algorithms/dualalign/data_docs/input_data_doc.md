# Input data

## `tables.json`

A JSON object of cohort tables. Required keys used by the runner:

| Key | Type | Description |
|-----|------|-------------|
| `age` / `sex` / `race` | object[] | Weighted persona values (`value`, `weight`) |
| `risk_factors` | object[] | `{name, prevalence}` rows sampled independently |
| `years` | int[] | Years relative to diagnosis, e.g. `[-8, -4, -1]` |
| `visit_types` | object | `early` / `mid` / `late` weighted visit-type lists |
| `keyword_count` | object | Base keyword counts per window |
| `category_prop` | object | Weighted lexicon categories per window |
| `lexicon` | object | Category → keyword lists |
| `annotation_labels` | string[] | Labels kept in `final.jsonl` |

Quick fixture: `io_data/input_data/tables.json`.
