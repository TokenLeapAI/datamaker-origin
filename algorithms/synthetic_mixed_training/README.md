# Synthetic Mixed Training

**Paper:** Synthetic Mixed Training: Scaling Parametric Knowledge Acquisition Beyond RAG  
**Authors:** Seungju Han, Konwoo Kim, Chanwoo Park, Benjamin Newman, Suhas Kotha, Jaehun Jung, James Zou, Yejin Choi (Stanford University, MIT, University of Washington)  
**arXiv:** [https://arxiv.org/abs/2603.23562](https://arxiv.org/abs/2603.23562)  
**GitHub:** none (this project is built from scratch)

## Pipeline description

This project implements the paper’s **Synthetic Mixed Training** data-generation recipe. Given domain source documents (with optional metadata) and a FineWeb-style replay pool, it synthesizes two complementary training streams—**open-ended QA with explained responses** and **Focal Rewriting Active Reading documents**—formats both with source metadata, mixes them 1:1, injects ~10% replay text, and writes a mixed JSONL corpus for continued pretraining.

Stages:

1. **Load inputs** — source docs (`id`, `text`, optional `doc_name` / `company` / `author`) and replay docs (`id`, `text`).
2. **Synthetic QA pairs** — LLM generates grounded open-ended `Question:` / `Answer:` pairs per source document.
3. **Explained responses** — second LLM pass regenerates each answer with a short explanation (the form used for training).
4. **Active Reading strategies** — LLM proposes document-specific rewrite strategies (`##` headings).
5. **Focal Rewriting AR docs** — rewrite each source under a strategy while conditioning on a synthetic question (“focus on the question”), to diversify document topics.
6. **Metadata formatting** — embed source metadata into QA and focal-AR training text.
7. **Mix + optional packing** — combine QA and focal-AR at 1:1, add FineWeb-style replay at `replay_ratio` (paper `0.1`), optionally pack shuffled instances with an EOD delimiter.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `story_aurora_01`, through stages 1–6 (mixing omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

```json
{
  "id": "story_aurora_01",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison",
  "text": "In the coastal town of Harborwick, the Aurora Clock stood in the square. Every winter solstice, its copper hands glowed blue for exactly seven minutes. Legend said the glow marked when the lighthouse keeper, Tomas Reed, once guided a lost ferry through fog using only the clock's pulse. Tomas kept a logbook under the clock's base, noting ferry names and tide heights. In 1987, the ferry North Star was saved when Tomas timed the glow against a falling tide of 1.4 meters. The town still rings a brass bell when the blue light begins."
}
```

### 2. Synthetic QA pairs → `qa_pairs.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "pair_index": 0,
  "question": "Where is the Aurora Clock located?",
  "draft_answer": "The Aurora Clock is located in the square of the coastal town of Harborwick.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 3. Explained responses → `qa_responses.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "pair_index": 0,
  "question": "Where is the Aurora Clock located?",
  "draft_answer": "The Aurora Clock is located in the square of the coastal town of Harborwick.",
  "response": "Explanation: The first sentence of the article explicitly states that \"the Aurora Clock stood in the square\" within the coastal town of Harborwick.\nAnswer: In the square",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 4. Active Reading strategies → `ar_strategies.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "strategy_index": 0,
  "strategy": "The Story Arc Method\nSince the document is a short narrative with a clear beginning, middle, and end, you can memorize it by visualizing the sequence of events rather than rote memorization.\n*   **The Setting:** Visualize the square in Harborwick and the specific object (Aurora Clock) with its unique copper hands.\n*   **The Event:** Imagine the Winter Solstice night, focusing on the specific sensory detail of the blue glow lasting exactly seven minutes.\n*   **The Legend:** Connect the glow to the lighthouse keeper, Tomas Reed, and the foggy rescue mission.\n*   **The Evidence:** Picture Tomas hiding his logbook under the clock base, noting specific data like ferry names and tide heights.\n*   **The Climax & Resolution:** Recall the year 1987, the specific ferry \"North Star,\" the precise tide height (1.4 meters), and the town's enduring tradition of ringing the brass bell when the light starts.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 5. Focal Rewriting AR docs → `focal_ar_docs.jsonl`

Rewrites the source under the strategy while conditioning on a synthetic question:

```json
{
  "source_id": "story_aurora_01",
  "strategy_index": 0,
  "query_index": 0,
  "strategy": "The Story Arc Method\n...",
  "query": "Where is the Aurora Clock located?",
  "synthetic_document": "Based on the **Story Arc Method** and the narrative provided, here is how we locate the clock by visualizing the story's setting:\n\n1.  **The Setting Visualization**: ...\n2.  **Context Clues**: ...\n3.  **Direct Answer from the Text**: The text states, \"the Aurora Clock stood in the square.\"\n\n**Conclusion:**\nThe Aurora Clock is located in **the square** of the coastal town of **Harborwick**.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 6. Metadata formatting (training text before mix)

**QA stream:**

```text
Document "The Aurora Clock" of QuaLITY Fiction by Mira Ellison.
Question: Where is the Aurora Clock located?
Explanation: The first sentence of the article explicitly states that "the Aurora Clock stood in the square" within the coastal town of Harborwick.
Answer: In the square
```

**Focal-AR stream:**

```text
Here's a learning strategy.
The Story Arc Method
...
Apply this strategy to the document "The Aurora Clock" of QuaLITY Fiction.
Output: Based on the **Story Arc Method** and the narrative provided, ...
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

From `synthetic_mixed_training/`, pick a sample config. Each writes outputs under `io_data/output_data/<sample>/`.

```bash
# Tiny smoke test (1 short fiction doc)
python3 run.py --config io_data/config/quick.yaml

# QuaLITY fiction stories (3 docs)
python3 run.py --config io_data/config/quality3.yaml

# FinanceBench 10-K filings (3 docs)
python3 run.py --config io_data/config/financebench3.yaml

# LongHealth clinical cases (3 docs)
python3 run.py --config io_data/config/longhealth3.yaml

# Include provenance fields on mixed_training.jsonl (source_id, question, …)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — extra fields on `mixed_training.jsonl` (`source_id`, `question`, `strategy`, `query`, metadata, `model`, `generated_at`)
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the timestamped run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample configs above are **smoke / small fixtures** (1–3 source docs, 10 FineWeb snippets, tiny per-doc budgets). The paper’s final recipe scales synthetic data up to ~**700M tokens** from full domain corpora. To approximate that **data-generation** pipeline (not continued pretraining or RAG eval), do the following.

### 1. Prepare full source documents

Paper Table 1 source sizes:

| Corpus | # source docs (paper) | Metadata to keep | Notes |
| --- | --- | --- | --- |
| QuaLITY | 265 | `doc_name`, `author` (stories) | Fictional long articles |
| LongHealth | 400 | case / patient identifiers as `doc_name` / `company` | Clinical documentation |
| FinanceBench | 1367 | `doc_name`, `company` | 10-K PDFs; paper OCRs with **olmOCR** before generation |

Convert each corpus to the seed JSONL schema (`id`, `text`, plus metadata fields). This repo only ships `*3.jsonl` samples under `io_data/input_data/`; full corpora are not included.

### 2. Prepare a FineWeb replay pool

Paper mixes FineWeb at **`replay_ratio: 0.1`**. Replace `fineweb10.jsonl` with a much larger replay JSONL (`id`, `text`) sampled from [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) so the 10% mix can keep up with the synthetic volume.

### 3. Raise generation budgets and decoding limits

Create a new YAML (copy a sample config) and point `seed_data` / `replay_data` / outputs at the full paths. Paper Appendix D settings vs sample defaults:

| Knob | Paper | Sample configs |
| --- | --- | --- |
| `qa_pairs_per_doc` | many (scale until token budget) | `2` |
| `strategies_per_doc` | many (`##` strategies) | `1` |
| `focal_docs_per_source` | many (pair strategies × questions) | `1` |
| `qa_max_tokens` | `2048` | `1024`–`2048` |
| `doc_max_tokens` | `4096` | `1024`–`2048` |
| `qa_temperature` / `qa_top_p` | `1.0` / `1.0` | already match |
| `doc_temperature` / `doc_top_p` | `0.7` / `0.95` | already match |
| `replay_ratio` | `0.1` | already `0.1` |
| `workers` | batched / vLLM | raise above `1` for throughput |

Increase per-doc counts until the mixed corpus approaches the target synthetic token scale (paper curves go to ~700M). Keep QA : Focal-AR at **1:1** (the mixer already does this).

### 4. Use paper-scale generators

Appendix D generator split for the final recipe:

- **QA pair / Focal query generation:** Llama 3.1 **8B** Instruct  
- **Explained responses + AR strategies + Focal rewrites:** Llama 3.1 **70B** Instruct (QuaLITY / LongHealth); **Qwen3-30B-A3B** Instruct on FinanceBench  

This code has a single config `model` for all LLM stages. For a faithful run, either (a) extend the config to separate question vs response/doc models, or (b) run with an 8B model through QA pairs, then switch `model` and resume (intermediates skip existing keys) for responses / strategies / focal docs. Prefer a strong OpenAI-compatible endpoint (local vLLM or OpenRouter) with enough concurrency via `workers`.

### 5. Optional packing

Paper packs shuffled instances to **2048 tokens** with an EOD delimiter. Set `pack_sequences: true`; note `sequence_length_chars` is a **character-length stand-in**, not true tokenizer packing.

### 6. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Continued pretraining (FSDP2, AdamW, LR search, 2 epochs, batch 16, seq 2048)
- RAG baselines and benchmark evaluation (QuaLITY / LongHealth / FinanceBench)
- WRAP / EntiGraph baselines
- olmOCR PDF preprocessing for FinanceBench
- Exact 700M-token budgeting / diversity analyses

Also known stand-ins vs the paper: the explained-response prompt is **reconstructed** (Appendix D prints Table 6 for pairs but not a separate response template); QA training-text formatting is inferred from the metadata guidance in Appendix B.
