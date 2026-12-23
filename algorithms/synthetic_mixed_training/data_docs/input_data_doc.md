# Input data

## Source documents JSONL

Domain documents used as grounding for synthetic QA and Focal Rewriting AR.

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Stable document id |
| `text` | yes | Source document body |
| `doc_name` | no | Title / document name for metadata formatting (defaults to `id`) |
| `company` | no | Organization / corpus label (FinanceBench-style metadata) |
| `author` | no | Optional author name |

Seeds under `io_data/input_data/`:
- `quick.jsonl` — quick-run fictional stories (`quick.yaml`)
- `quality3.jsonl` — 3 QuaLITY articles (`quality3.yaml`; full QuaLITY corpus is not shipped)
- `longhealth3.jsonl` — 3 LongHealth cases (`longhealth3.yaml`; full LongHealth corpus is not shipped)
- `financebench3.jsonl` — 3 FinanceBench filings (`financebench3.yaml`; full FinanceBench corpus is not shipped)


## `fineweb10.jsonl`

FineWeb replay fixture (paper mixes FineWeb at rate `0.1`).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Stable replay id |
| `text` | yes | Replay paragraph |

10 sampled FineWeb docs (`fineweb_01` … `fineweb_10`) from `HuggingFaceFW/fineweb` `sample-10BT`.
