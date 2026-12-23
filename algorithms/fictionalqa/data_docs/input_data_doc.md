# Input data

## `inspiration_words` (JSON)

The file is a JSON array of strings. The pipeline samples `n_inspiration_words` distinct words per seed and injects a year from `[year_min, year_max]` to diversify fictional premises.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| *(root)* | list[string] | yes | Inspiration-word bank |
| *(each element)* | string | yes | One inspiration word that may be sampled into a seed |

Quick-run fixture: `io_data/input_data/inspiration_words.json` (30-word bank). With `random_seed: 6025336` and `n_inspiration_words: 3`, the first seed samples `quarry`, `cipher`, `sentry` and year `1924`.

```json
["orchid", "harbor", "lantern", "granite", "thistle"]
```

(The snippet above is the first five fixture words; the file contains the full bank.)
