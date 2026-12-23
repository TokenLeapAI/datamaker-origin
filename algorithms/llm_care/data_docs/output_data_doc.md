# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `drafts.jsonl` | Generator drafts and optional corpus-revised records |
| `critiques.jsonl` | Section critic results and optional adviser/patch rows |
| `kept.jsonl` | One refined EMR per draft index |
| `run_summary.json` | Condition id, kept count, and the criteria slice used |
| `run.log` | DRAFT / CORPUS / OK / REVISE / KEEP logs (and full LLM I/O if `--print-llm-io`) |

## EMR object (six required string fields)

| Field | Type | Description |
|-------|------|-------------|
| `patient_info` | string | Sex and age text |
| `chief_complaint` | string | Reason for admission |
| `history_of_present_illness` | string | Disease progression |
| `hospital_course` | string | Examinations and treatments |
| `discharge_diagnosis` | string | Discharge diagnosis |
| `discharge_instructions` | string | Medications and follow-up text |

## `drafts.jsonl`

Draft row:

| Field | Type | Description |
|-------|------|-------------|
| `i` | int | 0-based draft index |
| `stage` | string | `draft` |
| `emr` | object | Parsed six-field EMR |

Corpus-revised row (only when the sex/age allocator emits feedback):

| Field | Type | Description |
|-------|------|-------------|
| `i` | int | Draft index |
| `stage` | string | `corpus_revised` |
| `feedback` | string | Allocator tip passed to `corpus_reviser` |
| `emr` | object | Revised six-field EMR |

## `critiques.jsonl`

Critic row:

| Field | Type | Description |
|-------|------|-------------|
| `i` | int | Draft index |
| `field` | string | Criterion field |
| `requirement` | string | Criterion text |
| `critic` | object | `{"meets_requirement": bool}` |

Refine row (only when the critic returns false and adviser/reviser succeed):

| Field | Type | Description |
|-------|------|-------------|
| `i` | int | Draft index |
| `field` | string | Criterion field that failed |
| `adviser` | object | `field_to_modify`, `modification_suggestion` |
| `patch` | object | Single revised field mapping |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `i` | int | Draft index |
| `condition_id` | string | Config `condition_id` |
| `condition` | string | Diagnosis name from `conditions.json` |
| `emr` | object | EMR after corpus nudge and section refine |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `condition_id` | string | Config condition id |
| `n` | int | Number of kept drafts |
| `criteria` | list | The `criteria[:max_criteria]` slice |

The process exits `1` if no drafts remain.
