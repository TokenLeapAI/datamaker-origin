# Input data

## `figures.jsonl`

One JSON object per line. Required fields:

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Unique figure / group id |
| `caption` | list[str] | One caption per image |
| `context` | list[list[str]] | In-text references per image |
| `image_paths` | list[str] | Relative to `input_data/` or project root (optional at runtime; missing files are skipped) |
| `image_primary_label` | list[str] or str | e.g. `Clinical Imaging` |
| `image_secondary_label` | list[str] or str | e.g. `magnetic resonance` |

Fixture ships 3 rows: 2 allowed clinical imaging samples + 1 rejected diagram. Image binaries are not shipped; set `ignore_image: true` for caption/context-only runs, or place files at the listed paths for multimodal calls.

## `eval_stems.jsonl`

Mock evaluation stems (`question` / `stem` / `text`) used only for light decontamination.
