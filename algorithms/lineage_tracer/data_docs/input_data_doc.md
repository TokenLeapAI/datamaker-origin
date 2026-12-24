# Input data

## `datasets.jsonl`

One JSON object per line. Seed datasets plus any catalog rows you already know.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Dataset id; a few aliases are canonicalized (`Stanford Alpaca`, `GSM8K`) |
| `name` | string | no | Display name |
| `release_date` | string | no | Date string; year is parsed for the `min_year` filter and anachronistic-edge check |
| `domain` | string | no | Used at leaf sampling; kept domains are `General`, `Math`, `Code`, `Science` |
| `docs` | string | no | Documentation text traced for upstream sources |
| `available` | bool | no | Default `true`; `false` rejects the dataset |
| `format` | string | no | Default `qa`; `non-qa` leaves are not sampled |

Quick fixture: five rows under `io_data/input_data/datasets.jsonl` (toy SFT mix, Alpaca, GSM8K, a 2018 dump, a non-QA wiki dump).

## `samples.jsonl`

Instruction rows sampled from selected leaf datasets.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable sample id |
| `dataset_id` | string | yes | Parent dataset id; matched after canonicalization |
| `instruction` | string | no | Instruction text |
| `input` | string | no | Optional input |
| `output` | string | no | Response text |

Quick fixture: seven rows (`a1`–`a3`, `g1`–`g2`, `m1`, `w1`).
