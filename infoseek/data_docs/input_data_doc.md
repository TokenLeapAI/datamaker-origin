# Input data

## `wiki_pages.jsonl`

One Wikipedia-style page per line.

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `title` | string | yes | Entity / page title (answer candidate for roots) |
| `text` | string | yes | Page body; include `<a href="URLEncodedTitle">...</a>` links for hops |
| `url` | string | no | Optional source URL |

Href keys match upstream InfoSeek: `urllib.parse.quote(title, safe="")`.
