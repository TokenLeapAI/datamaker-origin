# RAFT (Retrieval Augmented Fine-Tuning)

**Paper:** RAFT: Adapting Language Model to Domain Specific RAG  
**Authors:** Tianjun Zhang, Shishir G. Patil, Naman Jain, Sheng Shen, Matei Zaharia, Ion Stoica, Joseph E. Gonzalez (UC Berkeley)  
**arXiv:** [https://arxiv.org/abs/2403.10131](https://arxiv.org/abs/2403.10131)  
**GitHub:** [https://github.com/ShishirPatil/gorilla/tree/main/raft](https://github.com/ShishirPatil/gorilla/tree/main/raft)

## Pipeline description

This project implements the paper’s **RAFT** data-curation recipe. Given domain documents, it chunks them into passages, synthesizes questions per chunk, builds noisy RAG contexts (oracle ± distractors with oracle-inclusion probability \(P\)), generates chain-of-thought answers that quote the golden chunk, and writes RAFT triplets plus a completion-format JSONL for supervised fine-tuning.

Stages:

1. **Load documents** — JSONL with required `id` / `text`.
2. **Chunk** — fixed-size whitespace-token windows (stand-in for SemanticChunker).
3. **Generate questions** — LLM synthesizes questions answerable from each chunk.
4. **Distractors + oracle inclusion \(P\)** — sample distractor chunks; keep the golden chunk with probability \(P\), else replace it; shuffle.
5. **CoT answer** — LLM answers from the **oracle** chunk with `##begin_quote##` / `##end_quote##` citations and a final `<ANSWER>:` line.
6. **Emit triplets + completion** — write `raft_triplets.jsonl` and `completion.jsonl` (`prompt` / `completion`).

It does **not** fine-tune models or run PubMed / HotpotQA / APIBench eval.

## Example walkthrough (one chunk)

Below is one real path from `quick.yaml` for source `doc_berkeley`, chunk `0`, through stages 1–6. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load documents

```json
{
  "id": "doc_berkeley",
  "text": "The University of California, Berkeley was founded in 1868. It is a public research university in Berkeley, California. The Free Speech Movement began at Berkeley in 1964 after the arrest of Jack Weinberg in Sproul Plaza. Berkeley is known for strong programs in computer science, engineering, and the physical sciences. The campus sits on the eastern shore of San Francisco Bay and includes landmarks such as Sather Tower, also called the Campanile."
}
```

### 2. Chunk → whitespace windows (`chunk_size: 64`)

Oracle chunk `0` (truncated continuation of the Berkeley doc becomes chunk `1`):

```text
The University of California, Berkeley was founded in 1868. It is a public research university in Berkeley, California. The Free Speech Movement began at Berkeley in 1964 after the arrest of Jack Weinberg in Sproul Plaza. Berkeley is known for strong programs in computer science, engineering, and the physical sciences. The campus sits on the eastern shore of San Francisco Bay and includes landmarks
```

### 3. Generate questions → one question for chunk `0`

```text
When was the University of California, Berkeley founded?
```

### 4. Distractors + oracle inclusion \(P\)

With `distractors: 1` and `oracle_probability: 0.8`, the context mixes the golden chunk with one other chunk (here a RAFT-doc fragment), then shuffles. Example where the oracle was kept (`oracle_included: true`):

```json
{
  "title": [["placeholder_title", "placeholder_title"]],
  "sentences": [[
    "the model to ignore irrelevant retrieved passages at test time.",
    "The University of California, Berkeley was founded in 1868. It is a public research university in Berkeley, California. The Free Speech Movement began at Berkeley in 1964 after the arrest of Jack Weinberg in Sproul Plaza. Berkeley is known for strong programs in computer science, engineering, and the physical sciences. The campus sits on the eastern shore of San Francisco Bay and includes landmarks"
  ]]
}
```

### 5. CoT answer (oracle-grounded)

```text
To answer the question, I need to locate the specific sentence in the provided context that mentions the founding date of the University of California, Berkeley.

1.  **Scan the context for keywords**: I am looking for "founded" or dates associated with the university's establishment.
2.  **Locate relevant information**: The very first sentence of the context states: ##begin_quote##The University of California, Berkeley was founded in 1868.##end_quote##
3.  **Extract the answer**: The text explicitly identifies the year as 1868.
4.  **Formulate the final response**: Based on this direct statement, the university was founded in 1868.

<ANSWER>: 1868
```

### 6. Emit triplets + completion

**`raft_triplets.jsonl` (one record):**

```json
{
  "id": "c390d751-2dea-40ee-a1fc-dad258f63c13",
  "type": "general",
  "chunk_id": 0,
  "question": "When was the University of California, Berkeley founded?",
  "context": {
    "title": [["placeholder_title", "placeholder_title"]],
    "sentences": [["the model to ignore irrelevant retrieved passages at test time.", "The University of California, Berkeley was founded in 1868. ..."]]
  },
  "oracle_context": "The University of California, Berkeley was founded in 1868. ...",
  "cot_answer": "To answer the question, ...\n\n<ANSWER>: 1868",
  "instruction": " the model to ignore irrelevant retrieved passages at test time. \n The University of California, Berkeley was founded in 1868. ... \nWhen was the University of California, Berkeley founded?",
  "oracle_included": true
}
```

**`completion.jsonl` (same example):**

```json
{
  "prompt": " the model to ignore irrelevant retrieved passages at test time. \n The University of California, Berkeley was founded in 1868. ... \nWhen was the University of California, Berkeley founded?",
  "completion": "To answer the question, ...\n\n<ANSWER>: 1868"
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

From `raft/`, pick a sample config. Each writes outputs under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (2 short domain docs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, source_doc_id)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in triplet JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: within a run dir, skips existing `(chunk_id, question)` pairs already present in `raft_triplets.jsonl`.

For YAML config keys, input schemas, and output formats, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short docs, `chunk_size: 64`, 1 question/chunk, 1 distractor). The paper’s data-generation pipeline scales to full domain corpora (Wikipedia PDFs, PubMed, HotpotQA-style docs, API Zoo). To approximate that **data-generation** pipeline (not model fine-tuning or RAG eval), do the following.

### 1. Prepare full domain documents

Convert your domain corpus to the seed JSONL schema (`id`, `text`). Paper / upstream settings use large Wikipedia / domain PDFs and API documentation; this repo only ships `documents.jsonl` fixtures. Prefer real tokenizer-aware chunks when moving beyond the whitespace stand-in.

### 2. Raise chunking and synthesis budgets

Create a new YAML (copy `quick.yaml`) and point `documents` / outputs at the full paths. Paper / upstream defaults vs sample:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| `chunk_size` | 512 (SemanticChunker + embeddings) | `64` whitespace tokens |
| `questions_per_chunk` | `5` | `1` |
| `distractors` | `3`–`4` | `1` |
| `oracle_probability` (\(P\)) | often studied \(P < 1\) (default 1.0 in source) | `0.8` |
| Question / CoT model | GPT-4 | `qwen/qwen3.5-flash-02-23` |
| `cot_temperature` | `0` | already `0.0` |
| `cot_max_tokens` | `512` | already `512` |
| `workers` | parallel | raise above `1` for throughput |

Increase document volume and `questions_per_chunk` until you have enough SFT triplets for your domain. Keep distractor count high enough that training contexts resemble noisy retrieval.

### 3. Prefer SemanticChunker (optional fidelity)

Upstream gorilla `raft.py` chunks with LangChain **SemanticChunker** and OpenAI embeddings at 512 tokens. This repo uses contiguous whitespace-token windows. For a closer match, swap `lib/chunk.py` for embedding-based semantic chunking (or pre-chunk externally and feed already-split passages as separate docs).

### 4. Use a strong generator

Paper question + CoT generation uses **GPT-4**. Point `model` at a strong OpenAI-compatible endpoint (OpenAI, OpenRouter, or local vLLM) and raise `workers` for throughput. CoT should stay at temperature `0`.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- LLaMA / domain-model fine-tuning (paper training setup)
- PubMed / HotpotQA / APIBench / NQ / TriviaQA evaluation
- Azure AI Studio FT / upstream `eval.py`
- PDF / API Zoo loaders and HuggingFace Datasets / Arrow checkpoints
- Chat-format export beyond the completion JSONL

Also known stand-ins vs the paper: whitespace chunking instead of SemanticChunker + Ada; JSONL fixtures instead of PDF/API Zoo loaders; resume by `(chunk_id, question)` rather than HF Arrow checkpoints.
