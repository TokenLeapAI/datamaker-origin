# MTR-Suite

**Paper:** MTR-Suite: A Framework for Evaluating and Synthesizing Conversational Retrieval Benchmarks  
**Authors:** Junhao Ruan, Abudukeyumu Abudula, Bei Li, Yongjing Yin, Xinyu Liu, Kechen Jiao, Xin Chen, Jingang Wang, Xunliang Cai, Tong Xiao, Jingbo Zhu (Northeastern University, Meituan Inc., NiuTrans Research, Tsinghua University)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/rangehow/mtr-suite](https://github.com/rangehow/mtr-suite)

## Pipeline description

This project implements the paper’s **data curation + multi-agent dialogue synthesis** path, plus optional **MTR-EVAL** auditing. Given a Wikipedia-style corpus, it strips boilerplate, chunks and near-dedups passages, scores chunks with online quality/edu stand-ins, builds fixed-size document clusters via dense embeddings + FAISS greedy nearest-neighbor traversal, then synthesizes multi-turn conversational retrieval dialogues (Questioner → Responder → Polisher), optionally applies hard topic switches, and expands each conversation into per-turn retrieval samples. `evaluate.py` runs the four-metric LLM-as-a-Judge ensemble on those samples.

Stages:

1. **Load corpus** — JSONL with required `id` / `text`.
2. **Curate** — strip wiki tails → recursive chunk → Jaccard or MinHash-LSH near-dedup → min-length filter.
3. **Quality / edu filter** — online NVIDIA + FineWeb-EDU stand-ins (`quality_model`).
4. **Embed + greedy traversal clustering** — dense embeddings → FAISS neighbors → fixed-size document pools.
5. **Multi-turn Questioner + Responder** — sample docs from a cluster; Questioner emits `[doc_id] question`; Responder answers from the gold doc only; repeat for `num_turns`.
6. **Polisher (humanize)** — rewrite turn-2+ user queries to sound like real chat.
7. **Hard topic switch** (optional) — splice two dialogues at a mid turn (`switch_ratio`).
8. **Expand + write** — each conversation of \(T\) turns → \(T\) retrieval samples (`dialogues.jsonl`, `samples.jsonl`).
9. **Optional MTR-EVAL** — Query–Evidence Alignment, Evidence Completeness (Discriminability), Answer Faithfulness, Answer Quality.

It does **not** train retrievers, run local/GPU embedding weights, or evaluate Recall@k / NDCG.

## Example walkthrough (one cluster)

Below is one real path from `quick.yaml` for cluster `0` (Apollo-related chunks), through stages 1–6 and 8. Stage 7 topic switch is skipped (`switch_ratio: 0.0`). Intermediate fields like `model` / `generated_at` are omitted for brevity.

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

### 3. Quality / edu filter

Each chunk is scored by `quality_model` as JSON `{"quality": "High|Medium|Low", "edu_score": 0–5}`. Chunks below `min_quality` / `min_edu_score` are dropped before clustering.

### 4. Embed + greedy traversal clustering → cluster `0`

Chunks are embedded with `embedding_model`, then FAISS nearest-neighbor greedy walk builds fixed pools (`cluster_size: 3`), e.g.:

```text
cluster-0 ctxs: [apollo_11::c0, neil_armstrong::c0, saturn_v::c0]
```

### 5. Multi-turn Questioner + Responder → dialogue `cluster-0`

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

### 6. Polisher (humanize turn 2+)

Turn-1 query stays formal. Turn-2 user query is rewritten to sound like real chat:

```text
who designed the saturn v?
```

### 8. Expand + write → `dialogues.jsonl` / `samples.jsonl`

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

From `mtr_suite/`, pick a sample config. Synthesis writes under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (6 short Wikipedia-style fixtures)
python3 run.py --config io_data/config/quick.yaml

# Include provenance / ctxs / switch metadata
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Point `samples` in `eval_quick.yaml` at a prior run’s `samples.jsonl`, then:

```bash
python3 evaluate.py --config io_data/config/eval_quick.yaml
python3 evaluate.py --config io_data/config/eval_quick.yaml --print-llm-io
```

Writes `eval_mtr.json` / `eval_mtr.jsonl` under `io_data/output_data/`.

- **`--include-extra-fields`** — include `model`, `generated_at`, `ctxs`, `switch_turn`, and `cluster_idx_b` in synthesis JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short articles, `chunk_size: 400`, `cluster_size: 3`, `num_turns: 2`, `max_clusters: 2`). The paper’s synthesis path scales to Wikipedia-sized corpora and long multi-turn dialogues. To approximate that **data-generation** pipeline (not retriever training or full local MTR-EVAL), do the following.

### 1. Prepare a full corpus

Convert a Wikipedia dump (or domain corpus) to the seed JSONL schema (`id`, `text`). This repo only ships `corpus.jsonl` fixtures under `io_data/input_data/`; full dumps are not included.

### 2. Raise curation / clustering / dialogue budgets

Create a new YAML (copy `quick.yaml`) and point `corpus` / outputs at the full paths. Paper / upstream settings vs sample:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| Corpus size | Wikipedia-scale | 6 fixtures |
| `chunk_size` | ~1024–2048 chars | `400` |
| Dedup | MinHash-LSH | `jaccard` (also `minhash_lsh`) |
| Quality filter | NVIDIA + FineWeb-EDU HF | online LLM stand-ins (`min_quality` / `min_edu_score`) |
| Clustering | local dense + FAISS | online `embedding_model` + `faiss-cpu` |
| `cluster_size` | 5–8 | `3` |
| `docs_per_query` | 5 | `3` |
| `num_turns` | 8 (paper) / 12 (release) | `2` |
| `max_clusters` | large | `2` |
| `switch_ratio` | ~0.5 | `0.0` |
| `max_tokens` | up to ~8192 | `512` |
| Generator model | large open-source instruct | `qwen/qwen3.5-flash-02-23` |
| `embedding_model` | local / gte-Qwen-class | `qwen/qwen3-embedding-8b` |
| Judge ensemble | ~7 SOTA open-source | 2 ids in `eval_quick.yaml` |
| `workers` | cluster-parallel serving | `1` (sequential) |

Increase corpus size, `max_clusters`, `cluster_size`, and `num_turns` toward paper settings. Enable hard topic switch with `switch_ratio` around `0.5` once you have enough dialogues to pair. Expand `judge_models` toward a larger ensemble for audits.

### 3. Prefer strong embedders and generators

Paper clustering uses local dense embedders (e.g. SentenceTransformer / gte-Qwen). This repo uses an OpenAI-compatible embedding API + `faiss-cpu`. Point `embedding_model` / `model` / `quality_model` at strong endpoints and raise throughput (this quick run keeps generation sequential; `workers` is reserved). Keep Questioner/Responder temperature / `top_p` near `0.8` / `0.95`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Retriever / CDR training (`train/`)
- Retrieval Recall@k / NDCG / MRR evaluation (`eval/` embedding–index pipeline)
- Full 7-model local vLLM / SGLang auditing at Wikipedia scale
- Local FAISS GPU indexing and local SentenceTransformer / gte-Qwen weights
- Local NVIDIA quality-classifier-deberta / FineWeb-EDU HF classifier weights
- Cluster job scheduling (`hope run`), vLLM / SGLang local serving setup
- HuggingFace train/test dataset dumps beyond JSONL dialogues + samples

Also known stand-ins vs the paper: optional Jaccard instead of MinHash-LSH; online LLM quality/edu scores instead of local classifiers; online embeddings instead of local dense models; stdlib recursive split instead of langchain `RecursiveCharacterTextSplitter`.
