# HopWeaver

**Paper:** HopWeaver: Cross-Document Synthesis of High-Quality and Authentic Multi-Hop Questions  
**Authors:** Zhiyu Shen, Jiyuan Liu, Yunhe Pang, Yanghui Rao, Fu Lee Wang, Jianxing Yu (Sun Yat-sen University, Hong Kong Metropolitan University)  
**Venue:** ACL 2026  
**arXiv:** [https://arxiv.org/abs/2505.15087](https://arxiv.org/abs/2505.15087)  
**GitHub:** [https://github.com/Zh1yuShen/HopWeaver](https://github.com/Zh1yuShen/HopWeaver)

## Pipeline description

This project implements the paper’s **cross-document multi-hop question synthesis** path. Given an unstructured corpus (`id`, `title`, `contents`), it synthesizes **bridge** questions (entity bridge across two docs) and **comparison** questions (attribute comparison across two entity docs) via retrieve → LLM stage chains → polish.

Stages (bridge path):

1. **Load corpus** — JSONL with required `id` / `title` / `contents`.
2. **Sample source + extract bridge entity** — LLM picks a bridge entity, segments, and a complementary retrieval query.
3. **MMR retrieval** — TF-IDF or dense GTE+FAISS finds complementary target docs (`λ1`/`λ2`/`λ3`).
4. **Sub-questions** — LLM builds two sequential sub-Qs linked by the bridge entity.
5. **Multi-hop fusion** — hide the bridge; fuse into one multi-hop question (answer = Answer2).
6. **Polish** — PASS / ADJUST / REWORKED / REJECTED (REJECTED dropped).

Comparison path: extract entity+attrs → concreteness/comparability filter → query gen → retrieve Doc B → build comparison Q → polish.

It does **not** train a fine-tuned BGE reranker or run the paper’s LLM-as-Judge evaluation suite.

## Example walkthrough (one bridge question)

Below is one real path from `quick.yaml` (seed `42`) for source `nobel_physics` → target `theory_of_relativity`, through bridge stages 1–6. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load corpus

```json
{
  "id": "nobel_physics",
  "title": "Nobel Prize in Physics",
  "contents": "The Nobel Prize in Physics is an annual award established by the will of Alfred Nobel and first presented in 1901. It recognizes outstanding contributions to physics and is administered by the Royal Swedish Academy of Sciences. Early laureates include Wilhelm Röntgen for X-rays and later Marie and Pierre Curie with Henri Becquerel for radioactivity research. In 1921 the prize went to Albert Einstein for the photoelectric effect. The award ceremony is held in Stockholm each December, and laureates receive a medal, diploma, and monetary grant. Nominations are confidential for fifty years, and shared prizes are common when multiple researchers contribute to the same advance."
}
```

### 2. Bridge entity extraction

```json
{
  "name": "Albert Einstein",
  "type": "Person",
  "segments": [
    "Albert Einstein is a renowned physicist who was awarded the Nobel Prize in Physics in 1921. In that year, the prize went specifically to him for his explanation of the photoelectric effect, a discovery that fundamentally changed the understanding of light and energy."
  ],
  "query": "Albert Einstein quantum field theory applications instead of Nobel Prize photoelectric effect"
}
```

### 3. MMR retrieval → target `theory_of_relativity`

TF-IDF diverse retrieval (`retrieval_topk: 3`) yields candidates; after skipping invalid bridges (`albert_einstein`, `marie_curie`), the successful target is:

```json
{
  "id": "theory_of_relativity",
  "title": "Theory of Relativity",
  "contents": "The theory of relativity comprises Albert Einstein's special relativity (1905) and general relativity (1915). ... General relativity describes gravity as curvature of spacetime caused by mass and energy. ..."
}
```

### 4. Sub-questions

```text
Sub-question 1: For what specific phenomenon did the physicist receive the Nobel Prize in Physics in 1921?
Answer 1: Explanation of the photoelectric effect

Sub-question 2: How does Albert Einstein's general relativity describe the nature of gravity?
Answer 2: Curvature of spacetime caused by mass and energy
```

### 5. Multi-hop fusion

```json
{
  "multi_hop_question": "What is the description of gravity provided by the physicist who won the 1921 Nobel Prize in Physics for his explanation of the photoelectric effect?",
  "answer": "Curvature of spacetime caused by mass and energy"
}
```

### 6. Polish → `bridge_questions.jsonl`

Polisher status `REWORKED`:

```json
{
  "question_type": "bridge",
  "resume_key": "nobel_physics::theory_of_relativity::Albert Einstein",
  "source_doc_id": "nobel_physics",
  "target_doc_id": "theory_of_relativity",
  "bridge_entity": "Albert Einstein",
  "question": "What is the definition of gravity according to the theory developed by the scientist who was awarded the 1921 Nobel Prize in Physics specifically for explaining the photoelectric effect?",
  "answer": "Curvature of spacetime caused by mass and energy",
  "polish_status": "REWORKED"
}
```

(The same run also wrote one comparison question for `marie_curie` vs `albert_einstein` on Nobel year; see `comparison_questions.jsonl`.)

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

Dense wiki100k runs also need `torch`, `sentence-transformers`, `faiss-cpu` (listed in `requirements.txt`).

## Run

From `hopweaver/`, pick a sample config. Each run writes under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (6 short Wikipedia-style fixtures, TF-IDF)
python3 run.py --config io_data/config/quick.yaml

# Include provenance / intermediate fields in output JSONL
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Wiki 100k dense run (after preparing corpus + index):

```bash
python3 scripts/prepare_wiki100k.py
python3 run.py --config io_data/config/wiki100k.yaml
```

- **`--include-extra-fields`** — include provenance / intermediate fields in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. Inside a run dir, existing `resume_key` rows in each output JSONL are skipped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample configs above are **smoke / small fixtures** (`quick.yaml`: 6 docs, TF-IDF, 1 bridge + 1 comparison; `wiki100k.yaml`: 100k sample + dense GTE). The paper’s synthesis path scales to the full ~**3.23M** wiki18 corpus with dense retrieval and large question budgets. To approximate that **data-generation** pipeline (not reranker training or LLM-as-Judge eval), do the following.

### 1. Prepare a full corpus

Convert a Wikipedia-style dump to the seed JSONL schema (`id`, `title`, `contents`). Official data: [Shenzy2/HopWeaver_Data](https://huggingface.co/datasets/Shenzy2/HopWeaver_Data) (`wiki18_fulldoc_trimmed_4096.jsonl`, ~3.23M docs). This repo only ships `seed_corpus.jsonl`; use `scripts/prepare_wiki100k.py` (or `--method reservoir`) to sample 100k, or point `corpus` at a larger extract.

### 2. Build a dense index (paper-faithful retrieval)

Paper uses GTE embeddings + FAISS (IndexFlatIP) with MMR (`λ1=0.87`, `λ2=0.03`, `λ3=0.1`). For wiki-scale:

```bash
python3 scripts/build_dense_index.py  # after prepare_wiki100k.py, or on your corpus
```

Set `retrieval_backend: dense` and point `faiss_index` / `faiss_ids` / `faiss_embeddings` / `embedding_model` in YAML. `quick.yaml` uses TF-IDF as a stand-in.

### 3. Raise synthesis budgets and decoding limits

Create a new YAML (copy `wiki100k.yaml`) and raise counts toward paper scale:

| Knob | Paper / upstream | Sample `quick.yaml` | Sample `wiki100k.yaml` |
| --- | --- | --- | --- |
| Corpus size | ~3.23M wiki18 | 6 fixtures | 100k sample |
| `retrieval_backend` | dense GTE+FAISS | `tfidf` | `dense` |
| `retrieval_topk` | 5 | `3` | `5` |
| `bridge_count` / `comparison_count` | large | `1` / `1` | `10` / `10` |
| `entity_threshold` / `attribute_threshold` | 5 / 4 | `4` / `4` | `5` / `4` |
| `lambda1` / `lambda2` / `lambda3` | 0.87 / 0.03 / 0.1 | same | same |
| `max_tokens` | up to ~8192 | `2048` | `8192` |
| `temperature` | 0 | `0.0` | `0.0` |
| Generator | Gemini / QwQ / strong instruct | `qwen/qwen3.5-flash-02-23` | same |
| `retriever_type` | diverse (+ optional BGE-ft) | `diverse` | `diverse` |

Increase `bridge_count` / `comparison_count` and corpus size until you reach the target dataset size. Prefer a strong OpenAI-compatible endpoint with enough concurrency (`workers` is reserved; the quick run stays sequential).

### 4. Optional fine rerank

Paper optionally uses a fine-tuned BGE reranker for complementarity. This repo’s `retriever_type: rerank` is a **lexical complementarity stand-in**, not the trained BGE model.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Fine-tuned BGE reranker training (`train_reranker/`)
- LLM-as-Judge self-consistency, Q-Only / Q+Docs QA evaluation, retrieval metrics (MAP/NDCG)
- Full ~3.23M wiki end-to-end without sampling (disk / embed cost)
- FlashRAG / official `OpenaiGenerator` wiring (this code uses the OpenAI Python SDK)

Also known stand-ins vs the paper: TF-IDF for the quick fixture; lexical rerank instead of BGE-ft; single shared `model` for all LLM stages.
