# entigraph

**Paper:** Synthetic continued pretraining  
**Authors:** Zitong Yang, Neil Band, Shuangping Li, Emmanuel Candès, Tatsunori Hashimoto  
**arXiv:** [https://arxiv.org/abs/2409.07431](https://arxiv.org/abs/2409.07431)  
**GitHub:** [https://github.com/ZitongYang/Synthetic_Continued_Pretraining](https://github.com/ZitongYang/Synthetic_Continued_Pretraining)

## Pipeline description

This project implements a compact **EntiGraph** synthetic-CPT text recipe. Given source documents, it extracts salient entities with an LLM, then asks the LLM to write a relation paragraph grounded in the same document. Those synthetic paragraphs are the corpus stand-in for continued pretraining.

Stages:

1. **Load inputs** — source docs (`id`, `text`).
2. **Entity extraction** — prompt `prompts/entities.md` (`{text}`); parse non-empty lines, strip list numbering, keep at most 5 entities. Entity call uses hardcoded `temperature=0.2`, `max_tokens=128`. Write `entities.jsonl`.
3. **Relation analysis** — prompt `prompts/relations.md` (`{entities}`, `{text}`) with YAML `temperature` / `max_tokens`. The reply becomes synthetic `text`. Write `kept.jsonl`.
4. **Summary** — `run_summary.json` with `docs` and `kept` counts.

It does **not** enumerate entity pairs and triplets, mix RedPajama replay, continually pretrain Llama 3 8B, or evaluate QuALITY QA.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `a1`. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "a1",
  "text": "Alice met Bob in Paris to discuss the OpenMath project funded by NVIDIA."
}
```

### 2. Entity extraction → `entities.jsonl`

```json
{
  "id": "a1",
  "entities": ["Alice", "Bob", "Paris", "OpenMath project", "NVIDIA"]
}
```

### 3. Relation analysis → `kept.jsonl`

```json
{
  "id": "a1",
  "entities": ["Alice", "Bob", "Paris", "OpenMath project", "NVIDIA"],
  "text": "Based on the source text, Alice and Bob met in Paris specifically to discuss the OpenMath project, which is funded by NVIDIA. This establishes a direct connection where the two individuals collaborated on a specific initiative within that location, supported financially by the technology company.",
  "source_doc": "a1"
}
```

Every input document is written to `kept.jsonl` (there is no quality filter in this package).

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

From `entigraph/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture docs → ≤5 entities each → one relation paragraph)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short docs, one relation paragraph per doc, flash chat model). The paper’s EntiGraph run synthesizes a large corpus from QuALITY books. To approximate that **data-generation** pipeline (not CPT or evals), do the following.

### 1. Prepare the source corpus

Replace `documents.jsonl` with the domain books / articles (schema: `id`, `text`). The paper uses 265 QuALITY articles (~1.3M tokens, ~5k tokens each). That corpus is not shipped here.

### 2. Raise generation coverage

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | QuALITY 265 articles | 2 mock docs |
| entities | full salient list per article | hardcoded cap of 5 |
| relations | all entity **pairs and triplets** | one paragraph over the kept list |
| generator | `gpt-4-turbo` | `qwen/qwen3.5-flash-02-23` |
| synthetic size | ~455M tokens | two short paragraphs |
| `max_tokens` | long relation write-ups | `256` |

This package has no YAML keys for pair/triplet enumeration or an entity-count cap; those limits are hardcoded / single-call in `run.py`. Raise `max_tokens` and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong generator

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. The paper’s augmentation LM is `gpt-4-turbo`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Pair / triplet combinatorial relation sampling
- RedPajama replay and Llama 3 8B continued pretraining
- QuALITY closed-book QA and instruction-tuning evals
- Rephrase CPT baseline and the paper’s scaling analysis
- HuggingFace EntiGraph corpus / checkpoint downloads

Also known stand-ins vs the paper: flash chat model, two fixture docs, one relation call per doc, and YAML `reasoning` is loaded but not sent on the chat request.
