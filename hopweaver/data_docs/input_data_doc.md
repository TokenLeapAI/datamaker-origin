# Input data

## Corpus JSONL

Path: `io_data/input_data/seed_corpus.jsonl`

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `title` | yes | Document title (used in entity prompts) |
| `contents` | yes | Full document text |

Quick fixture: 6 short Wikipedia-style articles (`marie_curie`, `radium`, `pierre_curie`, `albert_einstein`, `theory_of_relativity`, `nobel_physics`) chosen so bridge and comparison retrieval can succeed without a dense index.

Wiki100k corpus (built by `scripts/prepare_wiki100k.py`):

| Path | Description |
|------|-------------|
| `io_data/input_data/wiki18_100k.jsonl` | 100k docs sampled from HF `Shenzy2/HopWeaver_Data` `wiki18_fulldoc_trimmed_4096.jsonl` (~3.23M full docs) |
| `io_data/input_data/wiki18_100k.faiss` | GTE IndexFlatIP |
| `io_data/input_data/wiki18_100k.ids.jsonl` | Row→doc id map |
| `io_data/input_data/wiki18_100k.npy` | L2-normalized embedding matrix for MMR |
