# MTR-Suite

**Paper:** MTR-Suite: A Framework for Evaluating and Synthesizing Conversational Retrieval Benchmarks  
**Authors:** Junhao Ruan, Abudukeyumu Abudula, Bei Li, Yongjing Yin, Xinyu Liu, Kechen Jiao, Xin Chen, Jingang Wang, Xunliang Cai, Tong Xiao, Jingbo Zhu (Northeastern University, Meituan Inc., NiuTrans Research, Tsinghua University)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/rangehow/mtr-suite](https://github.com/rangehow/mtr-suite)

## Pipeline description

This project implements the paper’s **data curation + multi-agent dialogue synthesis** path. Given a Wikipedia-style corpus, it strips boilerplate, chunks and near-dedups passages, builds fixed-size document clusters via greedy nearest-neighbor traversal, then synthesizes multi-turn conversational retrieval dialogues (Questioner → Responder → Polisher), optionally applies hard topic switches, and expands each conversation into per-turn retrieval samples.

Stages:

1. **Load corpus** — JSONL with required `id` / `text`.
2. **Curate** — strip wiki tails → recursive chunk → Jaccard near-dedup → min-length filter.
3. **Greedy traversal clustering** — TF-IDF neighbors → fixed-size document pools.
4. **Multi-turn Questioner + Responder** — sample docs from a cluster; Questioner emits `[doc_id] question`; Responder answers from the gold doc only; repeat for `num_turns`.
5. **Polisher (humanize)** — rewrite turn-2+ user queries to sound like real chat.
6. **Hard topic switch** (optional) — splice two dialogues at a mid turn (`switch_ratio`).
7. **Expand + write** — each conversation of \(T\) turns → \(T\) retrieval samples (`dialogues.jsonl`, `samples.jsonl`).

It does **not** train retrievers, run FAISS/GPU embeddings, or evaluate Recall@k / MTR-EVAL.

## Example walkthrough (one cluster)

Below is one real path from `quick.yaml` for cluster `0` (Apollo-related chunks), through stages 1–5 and 7. Stage 6 topic switch is skipped (`switch_ratio: 0.0`). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load corpus

```json
{
  "id": "apollo_11",
  "text": "Apollo 11 was the NASA spaceflight that first landed humans on the Moon. Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20, 1969 during the Apollo program. Armstrong became the first person to step onto the lunar surface. The mission fulfilled President John F. Kennedy's 1961 goal of landing a man on the Moon and returning him safely to Earth using the Saturn V rocket.\n\nSee also\n\nApollo program\n\nReferences\n\nNASA archives"
}
```

(Other fixtures in the same run: `saturn_v`, `neil_armstrong`, plus plant-biology articles.)

### 2. Curate → chunks

Wiki tails (`See also` / `References` / …) are stripped; text is recursively chunked (`chunk_size: 400`), near-deduped, and length-filtered. Example curated chunks that land in cluster `0`:

```text
apollo_11::c0   — Apollo 11 was the NASA spaceflight that first landed humans on the Moon. ...
neil_armstrong::c0 — Neil Alden Armstrong was an American astronaut ... first person to walk on the Moon ...
saturn_v::c0    — The Saturn V was an American super heavy-lift launch vehicle ... Wernher von Braun ...
```

### 3. Greedy traversal clustering → cluster `0`

With `cluster_size: 3`, TF-IDF greedy walk yields a fixed pool, e.g.:

```text
cluster-0 ctxs: [apollo_11::c0, neil_armstrong::c0, saturn_v::c0]
```

### 4. Multi-turn Questioner + Responder → dialogue `cluster-0`

Turn 1 (Questioner sees sampled docs; Responder answers from gold `apollo_11::c0` only):

```json
{
  "turn": 1,
  "query": "On what date did Commander Neil Armstrong and lunar module pilot Buzz Aldrin land the Apollo Lunar Module Eagle on the Moon?",
  "response": "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on the Moon on **July 20, 1969**. During this historic mission, Armstrong subsequently became the first person to step onto the lunar surface.",
  "ground_truth_document_idx": 0,
  "ground_truth_chunk_id": "apollo_11::c0"
}
```

Turn 2 (with history; gold `saturn_v::c0`) before polishing:

```json
{
  "turn": 2,
  "query": "Who designed the Saturn V under the Apollo program?",
  "response": "The design of the Saturn V launch vehicle was directed by **Wernher von Braun**. Under his leadership, this American super heavy-lift rocket was developed by NASA as part of the Apollo program to support Moon missions.",
  "ground_truth_document_idx": 2,
  "ground_truth_chunk_id": "saturn_v::c0"
}
```

### 5. Polisher (humanize turn 2+)

Turn-1 query stays formal. Turn-2 user query is rewritten to sound like real chat:

```text
who designed the saturn v?
```

### 7. Expand + write → `dialogues.jsonl` / `samples.jsonl`

Full conversation in `dialogues.jsonl`:

```json
{
  "dialogue_id": "cluster-0",
  "cluster_idx": 0,
  "messages": [
    {"role": "user", "content": "On what date did Commander Neil Armstrong and lunar module pilot Buzz Aldrin land the Apollo Lunar Module Eagle on the Moon?"},
    {"role": "assistant", "content": "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on the Moon on **July 20, 1969**. ..."},
    {"role": "user", "content": "who designed the saturn v?"},
    {"role": "assistant", "content": "The design of the Saturn V launch vehicle was directed by **Wernher von Braun**. ..."}
  ],
  "turns": ["... per-turn gold fields ..."]
}
```

Per-turn retrieval sample (`cluster-0::t1`) in `samples.jsonl`: history through turn 1, gold passage, and the cluster `ctxs` pool.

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

From `mtr_suite/`, pick a sample config. Each writes outputs under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (6 short Wikipedia-style fixtures)
python3 run.py --config io_data/config/quick.yaml

# Include provenance / ctxs / switch metadata
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — include `model`, `generated_at`, `ctxs`, `switch_turn` in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, and output formats, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short articles, `chunk_size: 400`, `cluster_size: 3`, `num_turns: 2`, `max_clusters: 2`). The paper’s synthesis path scales to Wikipedia-sized corpora and long multi-turn dialogues. To approximate that **data-generation** pipeline (not retriever training or MTR-EVAL), do the following.

### 1. Prepare a full corpus

Convert a Wikipedia dump (or domain corpus) to the seed JSONL schema (`id`, `text`). This repo only ships `corpus.jsonl` fixtures under `io_data/input_data/`; full dumps are not included.

### 2. Raise curation / clustering / dialogue budgets

Create a new YAML (copy `quick.yaml`) and point `corpus` / outputs at the full paths. Paper / upstream settings vs sample:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| Corpus size | Wikipedia-scale | 6 fixtures |
| `chunk_size` | ~1024–2048 chars | `400` |
| Dedup | MinHash-LSH | character 5-gram Jaccard (`0.9`) |
| Quality filter | NVIDIA + FineWeb-EDU classifiers | `min_chunk_chars` only |
| Clustering | dense embeddings + FAISS neighbors | TF-IDF cosine stand-in |
| `cluster_size` | 5–8 | `3` |
| `docs_per_query` | 5 | `3` |
| `num_turns` | 8 (paper) / 12 (release) | `2` |
| `max_clusters` | large | `2` |
| `switch_ratio` | ~0.5 | `0.0` |
| `max_tokens` | up to ~8192 | `512` |
| Generator model | large open-source instruct | `qwen/qwen3.5-flash-02-23` |
| `workers` | cluster-parallel serving | `1` (sequential) |

Increase corpus size, `max_clusters`, `cluster_size`, and `num_turns` toward paper settings. Enable hard topic switch with `switch_ratio` around `0.5` once you have enough dialogues to pair.

### 3. Prefer dense embeddings + FAISS (optional fidelity)

Upstream clustering embeds chunks (e.g. SentenceTransformer / gte-Qwen) and walks FAISS neighbors. This repo uses character TF-IDF cosine nearest neighbors (edges below sim 0.15 ignored). For a closer match, swap `lib/cluster.py` for embedding + FAISS neighbor graphs, or precompute neighbors externally.

### 4. Use a strong generator and parallel serving

Paper / release generation uses large open-source instruct models, often behind vLLM / SGLang. Point `model` at a strong OpenAI-compatible endpoint and raise throughput (this quick run keeps generation sequential; `workers` is reserved). Keep Questioner/Responder temperature / `top_p` near `0.8` / `0.95`.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Retriever / CDR training (`train/`)
- Retrieval evaluation metrics and MTR-EVAL multi-model ensemble auditing (`eval/`)
- FAISS GPU indexing and SentenceTransformer / gte-Qwen embeddings
- NVIDIA quality + FineWeb-EDU classifier inference
- Cluster job scheduling (`hope run`), vLLM / SGLang local serving setup
- HuggingFace train/test dataset dumps beyond JSONL dialogues + samples

Also known stand-ins vs the paper: Jaccard instead of MinHash-LSH; length gate instead of quality classifiers; TF-IDF instead of dense FAISS neighbors; stdlib recursive split instead of langchain `RecursiveCharacterTextSplitter`.
