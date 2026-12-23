# Hierarchical Synthetic Data Generation (HSDG)

**Paper:** Scaling Instruction-Tuned LLMs to Million-Token Contexts via Hierarchical Synthetic Data Generation  
**Authors:** Linda He, Jue Wang, Maurice Weber, Shang Zhu, Ben Athiwaratkun, Ce Zhang (Harvard University, Together AI, University of Chicago)  
**arXiv:** [https://arxiv.org/abs/2504.12637](https://arxiv.org/abs/2504.12637)  
**GitHub:** none (this project is built from the paper; no upstream open-source data pipeline)

## Pipeline description

This project implements the paper’s **Hierarchical Synthetic Data Generation** recipe. Given long book-like documents, it hierarchically splits each into medium / small chunks, summarizes small / medium / global levels, generates hierarchical + diverse (+ optional multi-hop) QA pairs, and assembles multi-document long-context instruction conversations with \(N_1\), \(N_2\), \(N_3\) and revisit probability.

Stages:

1. **Load documents** — JSONL with required `id` / `text` (optional `title`).
2. **Hierarchical split** — divide into medium chunks, each into small chunks (paper 12K / 4K; whitespace-token stand-in here).
3. **Hierarchical summarization** — LLM summarizes every small chunk, every medium chunk, and the full document.
4. **Hierarchical QA (Algorithm 1)** — SelectContext + hierarchy-aware / specific-detail QA turns.
5. **Diverse (+ optional multi-hop) QA** — sample Appendix B diverse prompts; with `multi_hop_prob`, add multi-chunk QAs.
6. **Multi-document conversation assembly (Sec 3.2)** — concatenate docs with \(N_1\) / \(N_2\) / \(N_3\) and `revisit_prob`.

It does **not** run RoPE-scaling SFT or RULER / InfiniteBench evaluation.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `book_patricians_excerpt`, through stages 1–5 (multi-document assembly omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

```json
{
  "id": "book_patricians_excerpt",
  "title": "The Patricians (fixture)",
  "text": "Produced by Charles Bowen from page scans provided by the Web Archive. In the coastal city of Velora, Lord Tausdorf prepared a banquet for visiting nobles. Althea arrived early, wary of Schindel's ambitions, while Francis sent only a letter of regret. Over wine, Tausdorf argued that justice in the republic was shaped by family pride rather than law. Bona listened quietly, remembering winters spent at the family's summer home on the cliffs. The next morning, Tausdorf met Althea in the olive grove for the first time since childhood, and their conversation turned to power, mercy, and the cost of revenge. When Schindel threatened to expose a forged decree, Althea urged restraint. By dusk, the banquet hall held Tausdorf, Althea, and Schindel, but not Francis, and the city bells marked a fragile truce."
}
```

### 2. Hierarchical split

With `small_chunk_tokens: 80` and `medium_chunk_tokens: 240`, the 132-token fixture fits in one medium chunk that splits into two small chunks of 80 and 52 whitespace tokens (stand-in for the paper’s 4K / 12K tokenizer split).

### 3. Hierarchical summarization → global summary

LLM summarizes small → medium → full document. Example `full_summary`:

```text
In Velora, Lord Tausdorf hosted a banquet where he claimed justice relies on family pride. Althea arrived early, wary of Schindel's ambitions, while Francis declined attendance. The next day, Tausdorf and Althea discussed power and revenge in an olive grove. When Schindel threatened to expose a forged decree, Althea urged restraint. By evening, the three gathered for a fragile truce, marking a tense political standoff without Francis.
```

### 4. Hierarchical QA → `per_doc_qa.jsonl` (`hierarchical_qas`)

```json
{
  "question": "Who was absent during the fragile truce that concluded the evening's events?",
  "answer": "Francis",
  "qa_type": "hierarchical",
  "chunk_level": "medium",
  "prompt_name": "hierarchy_aware"
}
```

```json
{
  "question": "Who declined to attend the gathering hosted by Lord Tausdorf?",
  "answer": "Francis",
  "qa_type": "hierarchical",
  "chunk_level": "small",
  "prompt_name": "specific_detail"
}
```

### 5. Diverse (+ multi-hop) QA → same `per_doc_qa.jsonl`

**Diverse:**

```json
{
  "question": "How does the state of the truce between Tausdorf, Althea, and Schindel later that evening compare to the earlier event where Althea urged restraint against Schindel's threats in the olive grove?",
  "answer": "The truce held that evening was fragile, whereas earlier Althea had actively urged restraint to prevent Schindel from carrying out threats of revenge.",
  "qa_type": "diverse",
  "chunk_level": "small",
  "prompt_name": "diverse_temporal"
}
```

**Multi-hop** (when sampled under `multi_hop_prob: 0.2`): a longer cross-chunk analysis QA tagged `qa_type: "multi_hop"`.

Per-document record shape written to `per_doc_qa.jsonl`:

```json
{
  "id": "book_patricians_excerpt",
  "text": "...",
  "full_summary": "In Velora, Lord Tausdorf hosted a banquet...",
  "hierarchical_qas": ["..."],
  "diverse_qas": ["..."],
  "multi_hop_qas": ["..."]
}
```

Stage 6 then packs multiple documents into one `conversations.jsonl` training conversation (omitted here).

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

From `hierarchical_synth/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 short book fixtures)
python3 run.py --config io_data/config/quick.yaml

# Optional: provenance fields in outputs
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields (`model`, `generated_at`, counts, summaries) in outputs
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the timestamped run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. Inside a run dir, generation skips document ids already present in `per_doc_qa.jsonl`.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short book excerpts, tiny chunk sizes and QA budgets). The paper scales to **7,772 books** and hundreds of thousands of QA pairs, then trains with stepwise RoPE scaling. To approximate that **data-generation** pipeline (not SFT or long-context eval), do the following.

### 1. Prepare full long documents

Paper uses Together **Long-Data-Collections** books as sources. Convert the corpus to the seed JSONL schema (`id`, `text`; optional `title`). This repo only ships `documents.jsonl` (2 short fixtures) under `io_data/input_data/`; the full book corpus is not included.

Point `documents` in a new YAML at your full JSONL path.

### 2. Raise chunk sizes and generation budgets

Create a new YAML (copy `quick.yaml`) and scale toward paper settings:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| documents | 7,772 books | 2 fixtures |
| `small_chunk_tokens` | 4K | `80` (whitespace stand-in) |
| `medium_chunk_tokens` | 12K | `240` |
| `n_hierarchical_questions` | ~25 / book | `2` |
| `n_diverse_questions` | ~50 / book | `2` |
| \(N_1\) / \(N_2\) / \(N_3\) | 5 / 9 / 3 (Sec 3.2) | `1` / `1` / `1` |
| `revisit_prob` | `0.6` | already `0.6` |
| `multi_hop_prob` | `0.2` (ablation) | already `0.2` |
| generator | Qwen-2-72B-Instruct | set `model` to a strong instruct endpoint |
| `workers` | high concurrency | raise above `1` for throughput |

Increase per-doc QA counts and chunk sizes until the conversation corpus approaches paper scale. Prefer a real tokenizer for 4K / 12K splits if you need exact length matching (this code uses whitespace tokens).

### 3. Prefer a faithful generator

Paper generates with **Qwen-2-72B-Instruct**. Prefer an OpenAI-compatible endpoint serving that (or a close instruct model) with enough concurrency via `workers`. Appendix B prompts are already under `prompts/`; the hierarchy-aware prompt is partially reconstructed from Figure 1 where Appendix B text was incomplete.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Stepwise RoPE scaling / FSDP / DeepSpeed Ulysses SFT
- RULER, InfiniteBench, LongBench, MMLU evaluation
- Answer-only loss masking / training packing
- Full Together Long-Data-Collections download tooling
- Ablation matrix sweeps (100K / 180K tables)

Also known stand-ins vs the paper: whitespace-token chunking (not the model tokenizer); hierarchy-aware prompt reconstructed from Figure 1; Section 3.2 \(N_2\)/\(N_3\) definitions preferred over Algorithm 2 label swaps.
