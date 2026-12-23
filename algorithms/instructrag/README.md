# instructrag

**Paper:** InstructRAG: Instructing Retrieval-Augmented Generation via Self-Synthesized Rationales  
**Authors:** Zhepei Wei, Wei-Lin Chen, Yu Meng  
**arXiv:** [https://arxiv.org/abs/2406.13629](https://arxiv.org/abs/2406.13629)  
**GitHub:** [https://github.com/weizhepei/InstructRAG](https://github.com/weizhepei/InstructRAG)

## Pipeline description

This project implements InstructRAG **rationale synthesis**. Given QA pairs and a retrieval corpus, it retrieves top-k passages with a lexical overlap scorer, asks an LLM to write a rationale that derives the gold answer from those passages, and keeps the row only if the gold answer string appears in the rationale.

Stages:

1. **Load inputs** — `qa.jsonl` (`id`, `question`, `answer`) and `corpus.jsonl` (`id`, `text`).
2. **Retrieve** — bag-of-words overlap (`lib/retrieve.py`): tokens `[a-z0-9]+` longer than 2 characters; score is the sum of query-term counts times doc-term counts; take `top_k` docs.
3. **Rationale generation** — prompt `prompts/rationale.md` (`{question}`, `{answer}`, `{docs}` formatted as `[id] text` lines).
4. **Consistency filter** — `consistent` is true iff `answer.lower()` is a substring of `rationale.lower()`. Write every attempt to `pairs_raw.jsonl`; keepers to `kept.jsonl`; misses to `filtered.jsonl`.
5. **Summary** — `run_summary.json` with `qa` and `kept`.

It does **not** train InstructRAG-ICL / InstructRAG-FT, run Contriever / DPR / GTR / BM25, or evaluate PopQA / TriviaQA / NQ / ASQA / 2WikiMultiHopQA.

## Example walkthrough (one QA pair)

Below is one real path from `quick.yaml` (`top_k: 2`) for fixture `q1`. Retrieval is deterministic on the shipped fixtures. LLM rationales can vary across runs.

### 1. Load inputs

QA:

```json
{
  "id": "q1",
  "question": "What pigment makes leaves green?",
  "answer": "chlorophyll"
}
```

Corpus rows used by retrieval include `d1` (“Chlorophyll is the green pigment…”), `d2` (photosynthesis / chloroplasts), and `d3` (Roman aqueducts).

### 2. Retrieve `top_k=2`

Overlap scores for `q1`: `d1=2`, `d2=0`, `d3=0`. Top-2 ids: `["d1", "d2"]`.

### 3–4. Rationale + consistency → `pairs_raw.jsonl` / `kept.jsonl`

```json
{
  "id": "q1",
  "question": "What pigment makes leaves green?",
  "answer": "chlorophyll",
  "retrieved": ["d1", "d2"],
  "rationale": "The answer is derived from **Document [d1]**, which explicitly states that \"Chlorophyll is the green pigment in plants.\" This sentence directly identifies chlorophyll as the specific substance responsible for the green coloration of leaves. While **Document [d2]** provides context about where photosynthesis occurs (in chloroplasts), it does not name the pigment itself;",
  "consistent": true
}
```

`consistent` is true because `chlorophyll` appears in the rationale. If the answer string is missing, the same fields are written to `filtered.jsonl` with `consistent: false`.

For `q2` (`"Where does photosynthesis occur?"` / `"chloroplasts"`), overlap scores are `d1=0`, `d2=1`, `d3=0`, so `retrieved` is `["d2", "d1"]`.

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

From `instructrag/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 QA fixtures + 3 passages → lexical top-2 → rationale + answer-substring keep)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 photosynthesis questions, 3 passages, lexical top-2, flash chat model). The paper synthesizes rationales on five knowledge-intensive RAG benchmarks. To approximate that **rationale-generation** pipeline (not ICL / SFT or evals), do the following.

### 1. Prepare QA and a retrieval corpus

Replace `qa.jsonl` and `corpus.jsonl` with your task and passages (schemas unchanged). The paper uses Wikipedia as the retrieval source and official splits for PopQA, TriviaQA, Natural Questions, ASQA, and 2WikiMultiHopQA. Those dumps are not shipped here.

### 2. Raise retrieval and generation knobs

Create a new YAML (copy `quick.yaml`) and point `qa` / `corpus` at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| tasks | PopQA / TriviaQA / NQ / ASQA / 2Wiki | 2 mock questions |
| retriever | Contriever, DPR, GTR, or BM25 | token-overlap counts |
| `top_k` | 5 (10 for 2Wiki) | `2` |
| rationale LM | `Meta-Llama-3-8B-Instruct` (default) | `qwen/qwen3.5-flash-02-23` |
| consistency | substring match of gold answer | same |
| `max_tokens` | rationale-length generations | `400` |

Raise `top_k` toward 5. This package has no dense retriever; swap in official retrieved docs only by putting those passages in `corpus.jsonl` (still ranked by overlap unless you pre-filter the corpus per question).

### 3. Prefer the paper’s rationale generator

Point `OPENAI_BASE_URL` / `model` at an instruct model comparable to Llama-3-8B-Instruct. Official rationale scripts live in [weizhepei/InstructRAG](https://github.com/weizhepei/InstructRAG).

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- InstructRAG-ICL demonstrations and InstructRAG-FT training
- Off-the-shelf dense / sparse retrievers and Wikipedia indexing
- Five-benchmark evals (accuracy, ASQA citation metrics)
- Ablations (no gold answer, template rationales, cross-model generators)

Also known stand-ins vs the paper: lexical overlap instead of Contriever/DPR/GTR/BM25; YAML `reasoning` is loaded but not sent on the chat request.
