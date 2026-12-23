# Input data

## `wiki_pages.jsonl`

One JSON object per line. Titles must be unique after URL-encoding (`quote(title, safe="")`). Duplicate encoded titles are rejected.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `title` | string | yes | Page / entity title; also the default QA answer for that root |
| `text` | string | yes | Page body; hops need wiki-style `<a href="URLEncodedTitle">…</a>` links |
| `url` | string | no | Source URL; missing values become `fixture://{encoded_title}` |

The loader adds `href` as the URL-encoded title. Linked pages are resolved by that key against `<a href>` targets in page text.

Quick fixture: eight pages under `io_data/input_data/wiki_pages.jsonl` (`Russet sparrow` cluster and `Scheutzian calculation engine` cluster). `quick.yaml` sets `root_titles` to those two titles.
