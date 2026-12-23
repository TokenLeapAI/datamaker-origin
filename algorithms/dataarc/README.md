# DataArc SynData Toolkit

**Paper:** DataArc-SynData-Toolkit: A Unified Closed-Loop Framework for Multi-Path, Multimodal, and Multilingual Data Synthesis  
**Authors:** Zhichao Shi, Cehao Yang, Hao Zhou, Xiaojun Wu, Huajie Li, Xuhui Jiang, Chengjin Xu, Yuanzhuo Wang, Jian Guo (DataArc Tech Ltd., IDEA Research, UCAS, ICT/CAS, HKUST(GZ))  
**arXiv:** [https://arxiv.org/abs/2605.08138](https://arxiv.org/abs/2605.08138)  
**GitHub:** [https://github.com/DataArcTech/DataArc-SynData-Toolkit](https://github.com/DataArcTech/DataArc-SynData-Toolkit)

## Pipeline description

This project implements a **minimal quick run** of the paper’s **local document → synthesize QA → closed-loop difficulty filter** path. Given domain text documents (and optional few-shot demos), it chunks passages, retrieves BM25 context, generates `{input, output}` samples, majority-vote validates answers, rewrites by difficulty, then categorizes into `solved` / `learnable` / `unsolved` JSONL for fine-tuning.

Stages:

1. **Load inputs** — domain docs (`id`, `text`) and optional demos (`input`, `output`).
2. **Chunk** — recursive character windows → `passages.jsonl` (stand-in for MinerU PDF parse).
3. **Keywords** — LLM extracts retrieval terms from the task instruction (+ demos); merge with `domain`.
4. **BM25 retrieve** — top-k unique passages as generation context.
5. **Pattern + generate** — LLM summarizes sample style, then writes QA pairs conditioned on a passage + pattern + demos.
6. **Majority-vote validate** — regenerate answers `vote_n` times; keep consensus output → `initial.jsonl`.
7. **Initial eval + rewrite** — base-model binary eval; rewrite harder (solved) / easier (unsolved) / keep (learnable); re-validate.
8. **Pass@n score + categorize** — fraction correct over `scoring_n` draws → `solved.jsonl` / `learnable.jsonl` / `unsolved.jsonl`.

It does **not** run MinerU PDF parsing, local vLLM, WebUI, web/image/distill paths, translation, or verl training.

## Example walkthrough (one sample)

Below is one real path from `quick.yaml` for a sample generated from the construction/distance passages in `doc2`, through stages 1–8. Intermediate fields like `model` / `generated_at` are omitted for brevity; long reasoning text is truncated.

### 1. Load inputs

```json
{
  "id": "doc2",
  "text": "Construction and distance problems also appear in grade school math. A robe takes 2 bolts of blue fiber and half that much white fiber, so 1 bolt of white fiber, totaling 3 bolts. James runs 3 sprints 3 times a week at 60 meters each sprint, so 9 sprints and 540 meters total. ..."
}
```

### 2. Chunk → `passages.jsonl`

```json
{
  "id": "doc2-c0",
  "doc_id": "doc2",
  "index": 0,
  "text": "Construction and distance problems also appear in grade school math. A robe takes 2 bolts of blue fiber and half that much white fiber, so 1 bolt of white fiber, totaling 3 bolts"
}
```

### 3–5. Keywords → retrieve → generate (initial sample before vote)

Keywords (merged with `domain: mathematics`): `grade school math`, `word problem`, `multi-step reasoning`, `basic arithmetic`, `numerical answer`, `mathematics`. BM25 returns top-k passages; the generator produces:

```json
{
  "input": "A construction crew is building a model house. The roof requires 4 bolts of blue fiber and half that amount of red fiber. They also need to buy an additional 3 bolts of insulation that cost $5 each. If the crew buys exactly what is needed for the roof and insulation, how many total bolts of material (fiber plus insulation) do they purchase?",
  "output": "To find the total number of bolts purchased, we need to calculate the amount of each material required and sum them up.\n\n**Step 1: Calculate the amount of blue fiber.**\n...\nTotal bolts = 4 + 2 + 3 = 9\n\n#### 9"
}
```

### 6. Majority-vote validate → `initial.jsonl`

Same `{input, output}` after consensus on the `####` final answer (here still `9`).

### 7. Initial eval + rewrite

Base-model eval labeled this sample **solved** (too easy), so the harder-rewrite prompt produced a rephrased construction problem (still answerable from the domain style). Learnable samples are kept unchanged.

### 8. Pass@n categorize

After rewrite + `scoring_n` draws, this sample landed in `solved.jsonl` with `score: 1.0`. A sibling bakery sample from the same run landed in `learnable.jsonl` with `score: 0.5`:

```json
{
  "input": "A bakery started with 50 muffins in the morning. By noon, they sold 15 muffins to a local cafe. Later, they baked an additional batch of 20 muffins. However, during the afternoon rush, they accidentally dropped and ruined 5 of the new muffins. If they sell each good muffin for $3, how much money did the bakery make from selling the remaining muffins?",
  "output": "First, calculate the number of muffins remaining after the morning sale: 50 - 15 = 35 muffins. ... #### 150",
  "score": 0.5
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

From `dataarc/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 short math passages, 2 demos, num_samples=2)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (id, model, generated_at)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in JSONL outputs
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short text docs, `num_samples=2`, `top_k=3`, `vote_n`/`scoring_n=2`). Upstream DataArc-SynData-Toolkit supports multi-path synthesis (local / web / distill / image), MinerU PDF ingest, vLLM base-model scoring, WebUI, multilingual translation, and verl post-training. To approximate a larger **local-document data-generation** run with this minimal code (not WebUI, training, or MinerU), do the following.

### 1. Prepare full source documents

Convert domain PDFs/docs to the seed JSONL schema (`id`, `text`). This repo only ships 2 short GSM8K-style passages under `io_data/input_data/`; full corpora are not included. For PDFs, run your own extractor (MinerU or similar) and write extracted text into JSONL. Optionally expand `demo_examples.jsonl` with task-matched few-shot `{input, output}` rows (include `####` final answers for GSM8K-style tasks).

### 2. Raise generation and filter budgets

Create a new YAML (copy `quick.yaml`) and point `documents` / `demo_examples` / outputs at the full paths. Upstream / paper-oriented settings vs sample defaults:

| Knob | Upstream / paper-oriented | Sample `quick.yaml` |
| --- | --- | --- |
| documents | PDF dir + MinerU | 2 text fixtures |
| `num_samples` | 10+ | `2` |
| `chunk_size` / `chunk_overlap` | `512` / `50` | `256` / `40` |
| `max_chunks` | all | `6` |
| `top_k` | often `1000` | `3` |
| `vote_n` / `scoring_n` | `8` / `8` | `2` / `2` |
| `comparison_method` | semantic BGE or `llm_judge` | `exact_match` |
| `model` / `base_model` | e.g. gpt-4o-mini / Qwen2.5-7B vLLM | same chat model both |
| `enable_translation` | optional Arabic/etc. | `false` (no-op) |
| `workers` | parallel buffers | `1` (sequential) |

### 3. Use stronger generators and a real base scorer

Point `model` at a strong OpenAI-compatible generator and `base_model` at the difficulty-scoring model you care about (paper / upstream often use a local vLLM 7B-class base). Prefer raising `vote_n` / `scoring_n` toward 8 and switching `comparison_method` to `llm_judge` when exact-match on `####` is too brittle.

### 4. What this repo still does not cover

Even after the steps above, the following paper / upstream pieces are **out of scope** here and must be done elsewhere:

- MinerU PDF parsing and multimodal (image/VQA) synthesis
- Web / HuggingFace crawl and model-distillation paths
- Local vLLM serving, SentenceTransformer / BGE semantic clustering
- Multilingual translation models
- WebUI / SSE interactive pipeline
- SFT / GRPO training (`verl`), DeepEval, and full post-training eval suites

Also known stand-ins vs upstream: pre-extracted JSONL text instead of MinerU; BM25-only retrieval with tiny `top_k`; chat API as difficulty scorer instead of vLLM; exact-match voting on answer tags instead of BGE semantic match.
