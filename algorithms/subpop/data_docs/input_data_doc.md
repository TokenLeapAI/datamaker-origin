# Input data

## `questions.jsonl`

One JSON object per line. Survey items.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `qkey` | string | yes | Stable question key |
| `survey` | string | yes | Survey family, e.g. `ATP` or `GSS` |
| `wave` | int | yes | Wave id; ATP prohibited / removed waves are dropped |
| `question` | string | yes | Question text |
| `options` | string[] | yes | Answer options; a trailing `Refused` option is ignored for the max-options check and later dropped from distributions |
| `redacted` | bool | no | If true, the question is dropped |
| `depends_on` | string or null | no | If set, the question is dropped as a follow-up |

Quick fixture: seven questions under `io_data/input_data/questions.jsonl`, including redacted, follow-up, too-many-options, near-duplicate climate, and GSS eval items.

## `respondents.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `respondent_id` | string | yes | Respondent id |
| `weight` | float | no | Aggregation weight; default `1.0` |
| `SEX` / `AGE` / `POLPARTY` | string | for listed attributes | Group labels |
| `answers` | object | yes | Map of `qkey` to the chosen option string |

Quick fixture: eight respondents under `io_data/input_data/respondents.jsonl`.
