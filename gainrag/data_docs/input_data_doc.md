# Input: QA with retrieved passages

JSONL path from config key `seed_data`. One JSON object per line. Stand-in for Contriever top-\(k\) retrieval over Wikipedia (paper Sec. 4.1 / Algorithm 1).

## Required fields

| Field | Type | Notes |
|-------|------|-------|
| `question` | string | Query \(q\) |
| `answers` | list[string] | Gold answers \(a\); non-empty |
| `ctxs` | list[object] | Retrieved passages; each needs non-empty `text` |

## Passage object (`ctxs[]`)

| Field | Type | Notes |
|-------|------|-------|
| `text` | string | Passage body (required) |
| `title` | string | Passage title (may be empty string) |
| `hasanswer` | bool | Optional; whether gold answer spans the passage |
| `score` | string / number | Optional retrieval score |

## Optional record fields

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Stable id; default `qa_<line_no>` if omitted |

## Quick fixture

`io_data/input_data/qa_retrieved.jsonl` — 3 short Hotpot-style QA items with 3 passages each (`top_k_passages: 3` in the quick config).
