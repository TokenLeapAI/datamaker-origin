# DataFlow

**Paper:** DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation in the Era of Data-Centric AI  
**Authors:** Hao Liang, Xiaochen Ma, Zhou Liu, Zhen Hao Wong, Zhengyang Zhao, Zimo Meng, Runming He, Chengyu Shen, Qifeng Cai, Zhaoyang Han, Meiyi Qiang, Yalin Feng, Tianyi Bai, Zewei Pan, Ziyi Guo, Yizhen Jiang, Jingwen Deng, Qijie You, Peichao Lai, Tianyu Guo, Chi Hsu Tsai, Hengyi Feng, Rui Hu, Wenkai Yu, Junbo Niu, Bohan Zeng, Ruichuan An, Lu Ma, Jihao Huang, Yaowei Zheng, Conghui He, Linpeng Tang, Bin Cui, Weinan E, Wentao Zhang (OpenDCAI)  
**arXiv:** [https://arxiv.org/abs/2512.16676](https://arxiv.org/abs/2512.16676)  
**GitHub:** [https://github.com/OpenDCAI/DataFlow](https://github.com/OpenDCAI/DataFlow)

## Pipeline description

This project implements a **minimal quick run** of DataFlow’s data-curation / synthesis pipelines (five use cases). It turns small JSONL fixtures into cleaned chunks, multi-hop / Condor / math / Text2SQL / agentic-RAG training rows. It does **not** run training, WebUI, MinerU, FlashRAG, or vLLM serving.

| Pipeline | Entry | Goal |
|----------|-------|------|
| `kb_qa` | `run_kb_qa.py` | Domain docs → clean chunks → multi-hop QA → Alpaca |
| `text_sft` | `run_text_sft.py` | Condor SFT (+ seed / filter modes) + Alpagasus |
| `reasoning` | `run_reasoning.py` | Math QA → difficulty + category + CoT |
| `text2sql` | `run_text2sql.py` | Schema+NL+SQL → training prompt + CoT (no live DB) |
| `agentic_rag` | `run_agentic_rag.py` | Docs → retrieval-needed atomic QA |

### `kb_qa` stages

1. **Load documents** — JSONL with `id` / `text`.
2. **Chunk** — char windows with overlap (`chunk_size` / `chunk_overlap` / `max_chunks`).
3. **Knowledge clean** — LLM wraps cleaned text in `<cleaned_start>`…`<cleaned_end>`.
4. **Multi-hop QA** — sliding sentence windows → LLM JSON QA; cap `num_q`.
5. **Alpaca export** — flatten to `{instruction, input, output}`.

### `text_sft` stages (condor mode)

1. **Sample Condor tags** — topic→domain→theme (+ optional task) from `condor_tags.json` (or config pins).
2. **Generate questions** — Easy / Medium / Hard tagged questions.
3. **Answer** — LLM answers each question.
4. **Critique + refine** — CondorRefiner improves the answer.
5. **Alpagasus filter** — keep scores in `[alpagasus_min_score, alpagasus_max_score]`.
6. **Write** — `sft.jsonl`.

Also supports `seed` (corpus → SFT JSON) and `filter` (rule + Alpagasus on existing SFT).

### `reasoning` stages

1. **Load math QA** — `instruction` (+ optional `golden_answer`).
2. **Difficulty** — LLM rating.
3. **Category** — primary / secondary category JSON.
4. **CoT answer** — generated chain-of-thought.
5. **Optional GT match** — keep only if boxed/final answer contains gold when `require_gt_match`.

### `text2sql` stages

1. **Load seed** — `schema`, `question`, `SQL`.
2. **Training prompt** — template fill (**no LLM**).
3. **CoT** — LLM reasoning conditioned on reference SQL.
4. **Heuristic difficulty** — JOIN / subquery / aggregate counts.

### `agentic_rag` stages

1. **Load docs** — `id` / `contents`.
2. **Identifier + conclusions** — content id and conclusion list.
3. **Question + clean QA** — generate then refine.
4. **No-doc / with-doc recall** — keep items that fail without the doc and succeed with it.

## Example walkthrough (`kb_qa`, one doc)

Below is one real path from `kb_qa_quick.yaml` for source `doc1`, through stages 1–5. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load documents

```json
{
  "id": "doc1",
  "text": "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight. Chlorophyll in plant leaves absorbs light energy. Plants form the base of most food chains on Earth. Without photosynthesis, animal life would lack both oxygen and primary energy sources."
}
```

### 2. Chunk → `chunks.jsonl`

```json
{
  "id": "doc1__chunk_0",
  "doc_id": "doc1",
  "index": 0,
  "content": "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight. Chlorophyll in plant leaves absorbs light energy. Plants form the base of most food chains on Earth. Without photosynthesis, animal life would lack both oxygen and primary energy sources.",
  "size": 276
}
```

### 3. Knowledge clean → `cleaned.jsonl`

```json
{
  "id": "doc1__chunk_0__cleaned",
  "doc_id": "doc1",
  "chunk_id": "doc1__chunk_0",
  "cleaned_text": "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight. Chlorophyll in plant leaves absorbs light energy. Plants form the base of most food chains on Earth. Without photosynthesis, animal life would lack both oxygen and primary energy sources."
}
```

### 4. Multi-hop QA → `qa.jsonl`

```json
{
  "id": "doc1__chunk_0__q0",
  "chunk_id": "doc1__chunk_0",
  "doc_id": "doc1",
  "question": "How does the mechanism of light absorption in plant leaves facilitate their role as the foundation of most food chains on Earth?",
  "answer": "Plants form the base of most food chains because chlorophyll in their leaves absorbs light energy, which powers photosynthesis to convert carbon dioxide and water into glucose.",
  "reasoning_steps": [
    {"step": "First, Chlorophyll in plant leaves absorbs light energy, which is the necessary input for photosynthesis to occur."},
    {"step": "Second, this absorbed energy drives the conversion of carbon dioxide and water into glucose (food), thereby enabling plants to produce the biomass that forms the base of most food chains on Earth."}
  ],
  "supporting_facts": [
    "Chlorophyll in plant leaves absorbs light energy.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight."
  ],
  "type": "biology_ecosystem"
}
```

### 5. Alpaca export → `alpaca.jsonl`

```json
{
  "instruction": "Answer the question based on the provided knowledge.",
  "input": "How does the mechanism of light absorption in plant leaves facilitate their role as the foundation of most food chains on Earth?",
  "output": "Plants form the base of most food chains because chlorophyll in their leaves absorbs light energy, which powers photosynthesis to convert carbon dioxide and water into glucose."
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

From `dataflow/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

Dispatcher:

```bash
python3 run.py --pipeline kb_qa --config io_data/config/kb_qa_quick.yaml
python3 run.py --pipeline text_sft --config io_data/config/text_sft_quick.yaml
python3 run.py --pipeline reasoning --config io_data/config/reasoning_quick.yaml
python3 run.py --pipeline text2sql --config io_data/config/text2sql_quick.yaml
python3 run.py --pipeline agentic_rag --config io_data/config/agentic_rag_quick.yaml
```

Or call each CLI directly:

```bash
python3 run_kb_qa.py --config io_data/config/kb_qa_quick.yaml
python3 run_text_sft.py --config io_data/config/text_sft_quick.yaml
python3 run_reasoning.py --config io_data/config/reasoning_quick.yaml
python3 run_text2sql.py --config io_data/config/text2sql_quick.yaml
python3 run_agentic_rag.py --config io_data/config/agentic_rag_quick.yaml
```

Shared flags:

- **`--include-extra-fields`** — provenance (`model`, `generated_at`, …)
- **`--print-llm-io`** — dump full LLM prompts/responses to stdout and the run log; off by default

Resume: existing output `id`s in the **current** run dir are skipped (fresh run dir each invocation). Per-record failures are skipped; exit `1` if any failures remain after partial success.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale / upstream run

The sample configs above are **smoke fixtures** (1–2 docs, tiny `num_q` / `num_samples` / `max_chunks`). Upstream DataFlow ships ~200 operators and six domain-general pipelines (text, math, code, Text-to-SQL, agentic RAG, knowledge extraction) plus DataFlow-Agent. To approximate a larger **data-generation** run with this minimal code (not WebUI, training, or MinerU), do the following.

### 1. Prepare full inputs

| Pipeline | Inputs to scale | Notes |
| --- | --- | --- |
| `kb_qa` | many `documents.jsonl` rows | Paper/upstream uses PDF→MinerU; here use pre-extracted text |
| `text_sft` | full Condor tag tree; larger `num_samples` | Truncated `condor_tags.json` in this repo |
| `reasoning` | large math QA sets | Optional `require_gt_match: true` with gold answers |
| `text2sql` | Spider-style schema+SQL seeds | No live DB execution in this port |
| `agentic_rag` | larger `rag_docs.jsonl`; raise `max_question` / `max_per_task` | Atomic path only (no FlashRAG stack) |

### 2. Raise generation budgets

Create new YAMLs (copy the `*_quick.yaml` files) and point paths at full corpora. Compared with quick defaults:

| Knob | Typical upstream / paper scale | Sample quick configs |
| --- | --- | --- |
| documents / seeds | full corpora | 1–2 fixtures |
| `chunk_size` / `max_chunks` | operator defaults / all chunks | `400` / `2` |
| `num_q` | many | `1` |
| `num_samples` (Condor) | `15+` | `3` |
| `max_question` / `max_per_task` | higher | `1` / `1` |
| `workers` | concurrent / batched | `1` (raise for throughput) |
| `model` | strong instruct LLMs | `qwen/qwen3.5-flash-02-23` |

### 3. Use paper-scale generators

Point `model` at a strong OpenAI-compatible endpoint (local vLLM or OpenRouter). Raise `workers` for throughput. For Text-to-SQL / agentic RAG fidelity beyond this port, use the full OpenDCAI/DataFlow operators (execution filters, FlashRAG, multi-hop expansion).

### 4. What this repo still does not cover

Even after the steps above, the following upstream / paper pieces are **out of scope** here and must be done elsewhere:

- DataFlow WebUI / visual pipeline builder and DataFlow-Agent operator synthesis
- MinerU / PDF parsing, FlashRAG retrieval stack, vLLM serving
- Full Condor tag tree, MetaPrompt multi-dimension eval, TreeInstruct
- Live SQL execution, CoT voting, correspondence filters
- Model training and downstream MATH / GSM8K / AIME / code / Text-to-SQL eval tables
- Code pipeline and large-scale knowledge-extraction pipeline

Also known stand-ins vs upstream: pre-extracted fixture text; truncated Condor tags; Text2SQL difficulty is a local JOIN/subquery/aggregate heuristic; agentic RAG keeps the atomic no-doc/with-doc path only.
