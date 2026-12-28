# Input data

## `articles.jsonl`

One JSON object per line. Source articles already split into paragraphs.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `article_id` | string | yes | Stable article id |
| `paragraphs` | object[] | yes | Paragraph list |
| `paragraphs[].section_title` | string | no | Section label copied onto kept paragraphs |
| `paragraphs[].text` | string | yes | Paragraph text. Tags are stripped. Rows need ≥20 letters and ≥ `min_tokens` tokens |

Quick fixture: three articles under `io_data/input_data/articles.jsonl` — an English clinical case with an admin paragraph and a table, a review/study article, and a French clinical case with a short note.

## `articles.xml`

Optional PMC-style XML. The runner splits on `</article>`, reads `article-id="..."`, and extracts `<p>` bodies as paragraphs with empty `section_title`.

Quick fixture: one hypertension-guideline paragraph under `io_data/input_data/articles.xml` (`pmc-xml-1`).
