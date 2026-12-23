# Input data

## `conditions.json`

JSON object mapping condition id → primary discharge diagnosis string.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `<condition_id>` | string | yes | Diagnosis name filled into `{condition}` in `prompts/generator.md` |

Quick fixture keys: `I63.900` (`Cerebral infarction`) and `I25.103` (`Coronary atherosclerotic heart disease`). `quick.yaml` uses `condition_id: I63.900`.

## `ref_targets.json`

JSON object mapping condition id → demographic targets used by the corpus sex/age nudge.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `sex.male` | float | yes | Target male fraction among drafts |
| `sex.female` | float | yes | Target female fraction (loaded; allocator uses `sex.male`) |
| `age_bins` | object | yes | Bin name → mass; missing ages are filled from the densest bin (`lo+2`) |

`I63.900` fixture: male `0.6`, age bins `40-49` / `50-59` / `60-69`. `I25.103` fixture: male `0.5`, age bins `60-69` / `70-79` / `80-89`.

## `criteria.json`

JSON array of two-element arrays. `run.py` keeps `criteria[:max_criteria]`.

| Position | Type | Description |
|----------|------|-------------|
| `0` | string | EMR field name (`chief_complaint`, `history_of_present_illness`, `hospital_course`, `discharge_instructions`, …) |
| `1` | string | Completeness requirement checked by the section critic |

Quick fixture: six completeness pairs; `max_criteria: 3` applies the first three (`chief_complaint` ×2, `history_of_present_illness` ×1).
