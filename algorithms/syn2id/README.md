# syn2id

**Paper:** On Synthetic Data Strategies for Domain-Specific Generative Retrieval  
**Authors:** Haoyang Wen, Jiang Guo, Yi Zhang, Jiarong Jiang, Zhiguo Wang (Carnegie Mellon University, AWS AI)  
**arXiv:** [https://arxiv.org/abs/2502.17957](https://arxiv.org/abs/2502.17957)  
**GitHub:** none (this project is built from the paper’s Appendix C prompts)

## Pipeline description

This project implements the paper’s **syn2id** data-curation recipe for domain-specific generative retrieval. Given a MultiHop-RAG-style domain corpus (documents + optional metadata), it chunks documents, synthesizes keyword semantic identifiers, builds interleaved Stage-1 SFT data (Context2ID + multi-granular / constraints Query2ID), then synthesizes Stage-2 preference pairs (difficult queries + hard negatives ranked above the positive).

Stages:

1. **Load corpus** — domain docs (`id`, `text`, optional `title` / `author` / `source` / `category` / `publish_time`).
2. **Chunk** — non-overlapping whitespace-token windows (stand-in for paper 256-token chunks).
3. **Semantic identifiers** — LLM keyword lists per chunk → joined identifier string.
4. **Context2ID** — pair each chunk text with its identifier (memorization).
5. **Multi-granular Query2ID** — chunk-level and sentence-level synthetic questions → identifier.
6. **Constraints Query2ID** — metadata-filtered questions (≥1 metadata constraint) → identifier.
7. **Interleave SFT** — interleave Context2ID with Query2ID for Stage-1 training JSONL.
8. **Preference QA** — difficult query–answer pairs per chunk.
9. **Hard-negative mining** — rank identifier surfaces with a TF-IDF stand-in for Stage-1 generative retrieval; keep negatives ranked above the positive (skip if positive is #1).

It does **not** train Mistral, run RPO, or evaluate HIT@K.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `doc_49ers_ravens`, chunk `doc_49ers_ravens::c0`, through stages 1–8. Preference mining for this chunk skipped (positive ranked #1); stage 9 shows a real pair from the same run. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load corpus

```json
{
  "id": "doc_49ers_ravens",
  "title": "Christmas Day preview: 49ers, Ravens square off",
  "author": "Alex Smith",
  "source": "Yardbarker",
  "category": "sports",
  "publish_time": "2023-12-25",
  "text": "Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek. San Francisco has racked up an NFL-leading 25 turnovers and has given up the second-fewest rushing yards (1,252). Baltimore boasts the league's most effective running game led by Lamar Jackson. The matchup could preview a Super Bowl rematch if both teams hold their seeding."
}
```

### 2. Chunk → whitespace windows (`chunk_size: 48`)

Chunk `doc_49ers_ravens::c0` (remainder becomes `::c1`):

```text
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek. San Francisco has racked up an NFL-leading 25 turnovers and has given up the second-fewest rushing yards (1,252). Baltimore boasts the league's most effective running game led by Lamar Jackson. The matchup could preview a
```

### 3. Semantic identifiers → `identifiers.jsonl`

```json
{
  "chunk_id": "doc_49ers_ravens::c0",
  "doc_id": "doc_49ers_ravens",
  "identifier": "Christmas Day preview | 49ers vs Ravens | Super Bowl sneak peek | NFL-leading turnovers (San Francisco) | Second-fewest rushing yards allowed | Lamar Jackson | Effective running game (Baltimore) #doc_49ers_ravens::c0",
  "keywords": [
    "Christmas Day preview",
    "49ers vs Ravens",
    "Super Bowl sneak peek",
    "NFL-leading turnovers (San Francisco)",
    "Second-fewest rushing yards allowed",
    "Lamar Jackson",
    "Effective running game (Baltimore)"
  ]
}
```

### 4–7. Context2ID + Query2ID (before interleave)

**Context2ID:**

```json
{
  "input": "Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek. ...",
  "output": "Christmas Day preview | 49ers vs Ravens | ... #doc_49ers_ravens::c0",
  "data_type": "context2id",
  "query_type": null,
  "doc_id": "doc_49ers_ravens",
  "chunk_id": "doc_49ers_ravens::c0"
}
```

**Chunk-level Query2ID:**

```json
{
  "input": "What NFL teams are set to play on Christmas Day in a potential Super Bowl preview?",
  "output": "Christmas Day preview | 49ers vs Ravens | ... #doc_49ers_ravens::c0",
  "data_type": "query2id",
  "query_type": "chunk",
  "doc_id": "doc_49ers_ravens",
  "chunk_id": "doc_49ers_ravens::c0"
}
```

**Sentence-level Query2ID:**

```json
{
  "input": "What teams are playing on Christmas Day?",
  "output": "Christmas Day preview | 49ers vs Ravens | ... #doc_49ers_ravens::c0",
  "data_type": "query2id",
  "query_type": "sentence",
  "doc_id": "doc_49ers_ravens",
  "chunk_id": "doc_49ers_ravens::c0"
}
```

**Constraints Query2ID** (metadata filter on Yardbarker / Alex Smith / date):

```json
{
  "input": "What sports article from Yardbarker written by Alex Smith on 2023-12-25 previews a matchup between the 49ers and Ravens?",
  "output": "Christmas Day preview | 49ers vs Ravens | ... #doc_49ers_ravens::c0",
  "data_type": "query2id",
  "query_type": "constraints",
  "doc_id": "doc_49ers_ravens",
  "chunk_id": "doc_49ers_ravens::c0"
}
```

### 8. Interleave → `sft_data.jsonl`

Context2ID is upsampled via interleaving with Query2ID. Example contiguous rows for this chunk:

```json
{"row_index": 0, "input": "What NFL teams are set to play on Christmas Day in a potential Super Bowl preview?", "output": "... #doc_49ers_ravens::c0", "data_type": "query2id", "query_type": "chunk", "doc_id": "doc_49ers_ravens", "chunk_id": "doc_49ers_ravens::c0"}
{"row_index": 1, "input": "Christmas Day preview: 49ers, Ravens square off ...", "output": "... #doc_49ers_ravens::c0", "data_type": "context2id", "query_type": null, "doc_id": "doc_49ers_ravens", "chunk_id": "doc_49ers_ravens::c0"}
{"row_index": 2, "input": "What teams are playing on Christmas Day?", "output": "... #doc_49ers_ravens::c0", "data_type": "query2id", "query_type": "sentence", "doc_id": "doc_49ers_ravens", "chunk_id": "doc_49ers_ravens::c0"}
```

### 9. Preference QA + hard negatives → `preference_pairs.jsonl`

For `doc_49ers_ravens::c0`, preference queries ranked the positive at #1 and were skipped (paper Sec. 4.3). A pair kept from the same `quick.yaml` run:

```json
{
  "query": "Which two teams are set to meet in a potential Super Bowl path clash with one relying on short-yardage efficiency and the other on an explosive offense?",
  "answer": "Chiefs host Bills",
  "positive_id": "doc_chiefs_bills::c0",
  "negative_id": "doc_49ers_ravens::c1",
  "positive_rank": 2,
  "negative_rank": 1
}
```

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `syn2id/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 short MultiHop-RAG-style docs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, ...)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing `chunk_id` / SFT / preference keys in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 short docs, `chunk_size: 48`, 1 query per unit). The paper’s data-generation pipeline scales to full MultiHop-RAG / AllSides / AGNews / NQ corpora with \(m_c = m_s = m_i = 10\) and preference QA \(m = 10\). To approximate that **data-generation** pipeline (not Mistral SFT / RPO or HIT@K eval), do the following.

### 1. Prepare full domain documents

Convert each corpus to the seed JSONL schema (`id`, `text`, plus MultiHop-RAG-style metadata when available). This repo only ships `corpus.jsonl` under `io_data/input_data/`; full corpora are not included.

### 2. Raise chunking and synthesis budgets

Create a new YAML (copy `quick.yaml`) and point `corpus` / outputs at the full paths. Paper settings vs sample defaults:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| `chunk_size` | 256 tokens | `48` whitespace tokens |
| `mc` / `ms` / `mi` | `10` | `1` |
| `max_sentences_per_chunk` | all sentences | `1` |
| `preference_queries_per_chunk` | `10` (NQ uses first 2) | `1` |
| `top_k_negatives` | `5` / `10` | `3` |
| Identifier LLM | Claude 3 Sonnet | `qwen/qwen3.5-flash-02-23` |
| Query / preference LLM | Mixtral 8x7B | same default `model` |
| `temperature` | `0.7` | already `0.7` |
| `workers` | batched / API | raise above `1` for throughput |

Increase per-unit counts until you have enough interleaved SFT and preference pairs for your domain.

### 3. Prefer a trained Stage-1 retriever for hard negatives (optional fidelity)

Paper Sec. 4.3 ranks candidates with the **trained Stage-1 generative retriever** (constrained beam search). This repo uses a **TF-IDF + Jaccard stand-in** over truncated keyword-identifier surfaces so hard negatives can appear on a tiny fixture. For a closer match, replace `lib/retrieve.py` with your trained identifier generator / ranker while keeping the same Sec. 4.3 selection rules (skip if positive@1; take negatives ranked above the positive).

### 4. Use paper-scale generators

Point `model` at strong OpenAI-compatible endpoints (or run identifier generation with a Claude-class model and query/preference stages with a Mixtral-class model by swapping `model` between stages / resume). Raise `workers` for throughput.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Mistral SFT / RPO training (Sec. 3.1, 4.1)
- Constrained beam search with Trie at inference
- Atomic-identifier experiments
- Off-the-shelf retriever baselines / HIT@K evaluation
- docT5query / Jaccard win-rate post-analysis
- Full MultiHop-RAG / AllSides / AGNews / NQ corpus packaging

Also known stand-ins vs the paper: whitespace chunking instead of model tokens; TF-IDF-on-identifiers instead of trained generative retrieval for hard negatives; first-chunk context for document-level constraints queries; `#chunk_id` suffix when keyword lists collide.
