# Input data

## `candidates.jsonl`

One JSON object per line. Mock Overton citation-linked science–policy pairs.

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique candidate id |
| `policy_id` | yes | Policy document id |
| `policy_text` | yes | Full (or fixture) policy text |
| `policy_page_count` | yes | Integer pages (≥1) |
| `cited_paper_count` | yes | Number of scientific papers cited by the policy |
| `paper_id` | yes | Cited paper id |
| `paper_title` | yes | Paper title |
| `paper_abstract` | yes | Abstract string; empty → dropped (SciSciNet miss) |
| `paper_full_text` | yes | Full paper text (may be short in fixtures) |
| `executive_summary` | no | Required for long docs (`page_count > max_policy_pages`) |
| `remaining_policy_text` | no | Remaining body for summary+remaining pair kind |

## `expert_refs.jsonl`

At least three expert-written paper–brief pairs for in-context polishing.

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique ref id |
| `paper_text` | yes | Sample scientific paper text |
| `brief_text` | yes | Sample policy brief text (four-section style) |
