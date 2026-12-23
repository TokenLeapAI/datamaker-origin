# Input data

## `seeds.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `question` | string | yes | Math problem text |
| `answer` | string | yes | Gold answer copied onto solution-aug kept rows (`s.get("answer")`) |

Quick fixture: two short word problems under `io_data/input_data/seeds.jsonl` (`s1` apples, `s2` rectangle area).

## `test_bank.jsonl`

Questions used only for decontamination of augmented problems.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Test item id (loaded; overlap uses `question`) |
| `question` | string | yes | Test question text compared by token Jaccard overlap |

Quick fixture: one row under `io_data/input_data/test_bank.jsonl` whose `question` matches seed `s1`.
