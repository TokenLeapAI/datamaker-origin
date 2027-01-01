# Input data

## `scenarios.jsonl`

One JSON object per line. SODA-style social scenarios.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable scenario id |
| `personx` / `persony` | string | yes | Speaker names filled into prompts |
| `speaker_x` | string | yes | Speaker X utterance; also the SFT `input` |
| `narrative` | string | yes | Scenario narrative |
| `head` / `relation` / `tail` | string | no | Optional SODA event fields; loaded and copied into prefixes, then unused by later stages |

Quick fixture: three scenarios under `io_data/input_data/scenarios.jsonl` (`s1` help out of a jam, `s2` introduce a monkey, `s3` bike ride to the park).
