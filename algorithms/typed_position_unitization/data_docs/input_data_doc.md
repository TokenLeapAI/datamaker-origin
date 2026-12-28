# Input data

## `corpus.jsonl`

One JSON object per line. GENIA-style sentences in three splits.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable sentence id |
| `split` | string | yes | `gold`, `mass`, or `unlabeled` |
| `text` | string | yes | Sentence text |
| `spans` | object[] | gold / unlabeled | Gold concept spans. Unlabeled rows may ship an empty list |
| `spans[].start` / `end` | int | gold | Character offsets; `end` is exclusive |
| `spans[].type` | string | gold | Concept type |
| `spans[].text` | string | gold | Surface span |
| `spans[].discontinuous` | bool | no | If true, the span is dropped in stage 1 |
| `positions` | object[] | mass | Typed positions |
| `positions[].index` | int | mass | Character index where `♦` is inserted |
| `positions[].type` | string | mass | Concept type at that position |

Empty gold rows (no remaining spans) are negatives. The runner keeps only the first `negative_keep` of them.

Quick fixture: eight sentences under `io_data/input_data/corpus.jsonl` — five gold (including one discontinuous span and two empty negatives), two mass, and one unlabeled.
