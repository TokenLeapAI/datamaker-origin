# Input data

## `web_docs` (JSONL)

Raw web documents to rephrase (paper: C4). Quick-run fixture: `io_data/input_data/web_docs.jsonl` (3 short docs inspired by Appendix H C4 examples).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `text` | yes | Document body |
| `url` | no | Optional source URL (passthrough only; unused by pipeline) |

## `pile_val` (JSONL)

Pile-like validation stand-in for `eval_perplexity.py`. Fixture: `io_data/input_data/pile_val.jsonl` (~50 short docs across Pile-inspired domains; not the real Pile).

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Unique document id |
| `domain` | yes | Domain label (e.g. `pile_arxiv`, `pile_github`) |
| `text` | yes | Document body scored for perplexity |

## `synthetic` (JSONL) — Appendix C analysis

Paired WRAP rephrases for `eval_analysis.py`. Quick fixture: `io_data/input_data/synthetic_fixture.jsonl`. You can also point the config at a synthesis run’s `synthetic.jsonl`.

| Field | Required | Description |
|-------|----------|-------------|
| `id` | yes | Synthetic row id (`{source_id}__{style}`) |
| `style` | yes | WRAP style (`easy` / `medium` / `hard` / `qa`) |
| `text` | yes | Filtered synthetic paraphrase |
| `source_id` | yes | Must match an `id` in `real_docs` / `web_docs` |
