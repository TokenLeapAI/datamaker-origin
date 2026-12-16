# Input data

## `io_data/input_data/seeds.jsonl`

One JSON object per line.

**Required fields**

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Unique |
| `text` | string | Raw document body |
| `collection` | string | One of `open_government`, `open_culture`, `open_science`, `open_code`, `open_web`, `open_semantic` |
| `license` | string | e.g. `public_domain`, `cc-by-4.0`, `mit` |
| `language` | string | Language code / name |

**Optional fields**

| Field | Type | Notes |
|-------|------|-------|
| `file_ext` | string | Open Code extension filter |
| `publication_year` | int | Open Culture PD rules |
| `author_death_year` | int | Open Culture life+70 |
| `author_region` | string | `us` / `non_us` / `unknown` |
| `pdf_hash` | string | Dedup key preference |
| `source_url` | string | Provenance |

The quick-run fixture mixes keep/reject examples: closed license, digit-heavy code, OCR noise, toxicity, and an exact text duplicate.
