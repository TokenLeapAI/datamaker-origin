# active_reading

**Paper:** Learning Facts at Scale with Active Reading  
**Authors:** Jessy Lin, Vincent-Pierre Berges, Xilun Chen, Wen-Tau Yih, Gargi Ghosh, Barlas Oğuz (FAIR / Meta)  
**arXiv:** [https://arxiv.org/abs/2508.09494](https://arxiv.org/abs/2508.09494)  
**GitHub:** none (paper prompts + HuggingFace artifacts; this project is built from the paper)

## Pipeline description

This project implements the paper’s **Active Reading** data-generation recipe. Given source documents and a small pretraining-replay pool, it self-generates document-specific learning strategies (task-agnostic or task-specific), instantiates each strategy on the source chunk to produce synthetic study text, mixes synthetics with ~10% replay, and writes JSONL corpora for continued pretraining / factual finetuning.

Stages:

1. **Load inputs** — source docs (`id`, `text`) and replay docs (`id`, `text`).
2. **Strategy generation** — LLM proposes document-specific learning strategies (`##` headings; agnostic D.3.1 or specific D.3.2).
3. **Data instantiation** — rewrite / study each source under a kept strategy (Appendix D.3).
4. **Replay mixture + completion export** — combine synthetics with replay at `replay_mix_ratio` (paper ~0.1); emit completion-format JSONL.

It does **not** fine-tune models, download full Wikipedia / FinanceBench / DCLM, or reproduce 4B-word / 1T-token runs.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `wiki_european_fan_worm`, through stages 1–3 (mixing omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

```json
{
  "id": "wiki_european_fan_worm",
  "text": "The European fan worm (Sabella spallanzanii) is a marine polychaete native to the northeastern Atlantic Ocean, the North Sea, and the Mediterranean Sea. It is found along coasts of the United Kingdom, Ireland, France, Spain, Portugal, Italy, Greece, and Turkey. Adults build leathery tubes that can exceed 40 cm in length and filter feed using a crown of radioles. The species was introduced to Australian waters, where it is considered invasive and can foul marine infrastructure."
}
```

### 2. Strategy generation → `strategies.jsonl`

With `strategy_mode: agnostic` and `strategies_per_doc: 1`:

```json
{
  "id": "wiki_european_fan_worm__s0",
  "source_id": "wiki_european_fan_worm",
  "strategy_index": 0,
  "strategy": "Create a Visual Mind Map for Spatial Relationships\nSince the document lists specific geographic locations (native vs. introduced), drawing a mind map is highly effective. Place \"European Fan Worm\" in the center. Draw one branch to the \"Native Range\" and list the oceans/regions, then draw a second branch to \"Introduced Range\" (Australia). Visually connecting the UK, Ireland, France, etc., helps reinforce the distinction between where it naturally lives versus where it has become invasive.",
  "mode": "agnostic"
}
```

### 3. Data instantiation → `synthetic.jsonl`

```json
{
  "id": "wiki_european_fan_worm__ar0",
  "source_id": "wiki_european_fan_worm",
  "strategy_index": 0,
  "strategy": "Create a Visual Mind Map for Spatial Relationships\n...",
  "text": "Based on the learning strategy you provided, here is the Visual Mind Map for the European Fan Worm (Sabella spallanzanii)... CENTER NODE: European Fan Worm ... BRANCH 1: Native Range (Northeastern Atlantic, North Sea, Mediterranean; UK, Ireland, France, ...) ... BRANCH 2: Introduced Range (Australia; invasive; fouls marine infrastructure)..."
}
```

(Stage 4 mixes these synthetics with replay rows from `replay.jsonl` into `mixture.jsonl` and writes `completion.jsonl`; omitted here.)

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

From `active_reading/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture docs → 1 strategy each → synthetic + ~10% replay mix)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, …)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in JSONL outputs
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. Inside a run dir, instantiation skips `(source_id, strategy_index)` pairs already present in `synthetic.jsonl`.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 mock docs, `strategies_per_doc: 1`, flash chat model). The paper scales Active Reading to billions of synthetic words (and WikiExpert-scale continued pretraining). To approximate that **data-generation** pipeline (not model training or evals), do the following.

### 1. Prepare full source corpora

Replace `documents.jsonl` with Wikipedia articles / FinanceBench disclosures / SimpleWikiQA-grounded pages (schema: `id`, `text`). Replace `replay.jsonl` with a DCLM-style pretraining pool for the ~10% mix.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | Wikipedia / FinanceBench | 2 mock docs |
| `strategy_mode` | agnostic or specific | `agnostic` |
| `strategies_per_doc` | many (scale to ~4B words) | `1` |
| generator | Llama 3.1 8B Base | `qwen/qwen3.5-flash-02-23` |
| `replay_mix_ratio` | ~10% DCLM | `0.1` with 2 fixture replay docs |
| `max_tokens` | long study docs | `1024` |
| `workers` | multi-process at scale | `1` |

Raise `strategies_per_doc`, `max_tokens`, and `workers`; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server with enough concurrency via `workers`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Model training / SFT / continued pretraining / WikiExpert 1T-token runs
- Full Wikipedia / FinanceBench / HF 1.8B-row dataset downloads
- Experiments / scaling laws / Self-BLEU diversity metrics / GPT-4o grading
- Guardrail evals (OBQA, MMLU, …)
- Baseline pipelines as primary product (vanilla repeat, paraphrasing, synth QA)

Also known stand-ins vs the paper: flash chat model + tiny strategy counts on the smoke fixture; count-based ~10% replay mix at the data level instead of in-training DCLM mixing.
