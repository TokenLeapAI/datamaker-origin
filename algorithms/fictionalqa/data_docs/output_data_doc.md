# Output data

All artifacts for a run live under `io_data/output_data/run-<timestamp>/`.

## Primary artifacts

### `seeds.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `event_id` | string | Zero-padded index (`000`) |
| `seed` | string | Fictional event premise |
| `year` | int | Sampled inspiration year |
| `inspiration_words` | list[str] | Words forced into the seed |
| `model` / `generated_at` | string | Provenance |

### `fictsheets.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `event_id` | string | |
| `fictsheet` | string | Full structured outline |
| `entities` / `events` / `locations` / `times` / `reasons` | string | Best-effort section parse |

### `fictions.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `event_id` | string | |
| `fiction_id` | string | `event_000_style_news_num_000` |
| `style` | string | news / social / encyclopedia / corporate / blog |
| `fiction` | string | Webtext-like document body |
| `keywords` | list[str] | Injected style keywords |

### `fict_qa.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `question_id` | string | `{fiction_id}_question_000` |
| `fict` / `question` / `span_answer` / `natural_answer` | string | |
| `duplicate_relationship` | string\|null | `exact` or null |
| `duplicate_root` | string | Canonical question id |

### `blind_grades.jsonl` / `informed_grades.jsonl`

Answer attempts plus binary grades (`grade` 0/1) and reasoning.

### `filtered_qa.jsonl`

Root questions with blind `grade=0` (infeasible without the fiction), plus blind attempt fields.

### `mcq.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `choices` | list[str] | Length 4; correct at `target_idx` |
| `distractors` | list[str] | Three wrong answers |
| `natural_answer` | string | Gold short answer |

### `completion.jsonl`

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `question_id` |
| `prompt` | string | Question |
| `completion` | string | `natural_answer` |

## Intermediates

Per-run debug artifacts (not config keys): `inspiration_words_snapshot.json`, `*_raw.jsonl`, `filter_decisions.jsonl`, `run_summary.json`, `run.log`.
