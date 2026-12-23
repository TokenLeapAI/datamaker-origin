# optimsyn

**Paper:** OptimSyn: Influence-Guided Rubrics Optimization for Synthetic Data Generation  
**Authors:** Zhiting Fan, Ruizhe Chen, Tianxiang Hu, Ru Peng, Zenan Huang, Haokai Xu, Yixin Chen, Jian Wu, Junbo Zhao, Zuozhu Liu (Zhejiang University / Inclusion AI / Ant Group)  
**arXiv:** [https://arxiv.org/abs/2604.00536](https://arxiv.org/abs/2604.00536)  
**GitHub:** [https://github.com/FanZT6/OptimSyn](https://github.com/FanZT6/OptimSyn) (`data_synthesis/`)

## Pipeline description

This project implements a smoke-scale stand-in of the paper’s **OptimSyn** rubric-guided synthesis recipe. Given seed documents and a tiny validation set, it generates seed-specific rubrics, synthesizes teacher QA under those rubrics, applies validity checks plus an influence-proxy refine loop, and writes synthetic QA JSONL.

Stages:

1. **Load inputs** — take the first `max_docs` documents; load validation QA. Build a TF-IDF space over validation Q+A text plus document text.
2. **Rubric generation** — LLM writes a four-key rubric for the document and domain (`Prompt-related`, `Response-related`, `Prompt-Response alignment`, `Technical/trainability aspects`).
3. **QA synthesis** — LLM writes one chat-style QA pair under that rubric (`messages` with user / assistant turns).
4. **Validity** — keep only if question and answer are each at least 8 characters and not identical (case-insensitive).
5. **Influence proxy + refine** — score max TF-IDF cosine of the QA text vs validation items. If the score is below `influence_refine_threshold`, rewrite the rubric and regenerate QA, up to `refine_rounds` times.
6. **Emit** — `rubrics.jsonl` and `qa_sft.jsonl`; invalid or failed docs go to `rejected.jsonl`.

It does **not** run LoRA warmup, GRPO, or true influence gradients.

## Example walkthrough (one seed doc)

Below is one real path from `quick.yaml` for seed `hss_rome`. LLM rubric and QA text can vary across runs.

### 1. Load inputs

```json
{
  "id": "hss_rome",
  "domain": "history",
  "text": "The Roman Republic developed checks and balances among consuls, the Senate, and popular assemblies. The Struggle of the Orders gradually extended political rights to plebeians. Military expansion brought wealth and also social tensions that contributed to later civil wars."
}
```

```json
{
  "id": "v1",
  "question": "What political institutions checked power in the Roman Republic?",
  "answer": "Consuls, the Senate, and popular assemblies."
}
```

With `max_docs: 2`, the run uses `hss_rome` then `med_insulin` (the third fixture doc, `hss_enlighten`, is not processed).

### 2. Rubric → `rubrics.jsonl`

```json
{
  "doc_id": "hss_rome",
  "domain": "history",
  "rubric": {
    "Prompt-related": "The selected question type is 'Essay', which demands a prompt that explicitly frames the historical context of the Roman Republic's structural evolution ...",
    "Response-related": "For an essay-style response derived from this document, 'reasoning depth' becomes the primary quality dimension ...",
    "Prompt-Response alignment": "Question and answer must align.",
    "Technical/trainability aspects": "Valid JSON, no PII, concise."
  },
  "influence_proxy": 0.5081846512180255
}
```

The first-pass influence proxy `0.508` is already above `influence_refine_threshold: 0.25`, so this doc skipped the refine loop.

### 3–5. QA, validity → `qa_sft.jsonl`

```json
{
  "id": "hss_rome__qa",
  "source_doc_id": "hss_rome",
  "domain": "history",
  "influence_proxy": 0.5081846512180255,
  "messages": [
    {"role": "system", "content": "you are a helpful assistent."},
    {"role": "user", "content": "Analyze the structural evolution of the Roman Republic by synthesizing the interplay between its political checks and balances, the social stratification resulting from the Struggle of the Orders, and the impacts of military expansion. Construct a coherent argument explaining how these factors collectively contributed to the eventual emergence of civil wars, ensuring your analysis remains grounded in the causal relationships between institutional reform, social tension, and wealth accumulation without introducing external interpretations."},
    {"role": "assistant", "content": "The structural evolution of the Roman Republic was defined by a complex dynamic between political institutions, social hierarchy, and military outcomes that ultimately destabilized the state. ..."}
  ],
  "question": "Analyze the structural evolution of the Roman Republic by synthesizing the interplay between its political checks and balances, the social stratification resulting from the Struggle of the Orders, and the impacts of military expansion. Construct a coherent argument explaining how these factors collectively contributed to the eventual emergence of civil wars, ensuring your analysis remains grounded in the causal relationships between institutional reform, social tension, and wealth accumulation without introducing external interpretations.",
  "answer": "The structural evolution of the Roman Republic was defined by a complex dynamic between political institutions, social hierarchy, and military outcomes that ultimately destabilized the state. Initially, the Republic established a system of checks and balances among the consuls, the Senate, and popular assemblies. This framework was designed to prevent tyranny by distributing power across different branches of government. Concurrently, the Struggle of the Orders served as a critical mechanism for social adjustment, gradually extending political rights to the plebeians and attempting to mitigate class friction within this institutional structure.\n\nHowever, the trajectory of the Republic shifted dramatically with military expansion. While this expansion generated significant wealth, it simultaneously exacerbated existing social tensions. The influx of resources likely widened the gap between social classes and altered the loyalty dynamics of the military, creating an environment ripe for conflict. These accumulated social tensions, stemming from the interplay of unequal wealth distribution and the limitations of the evolving political structure, became the primary catalyst for later civil wars. Thus, the very mechanisms intended to stabilize the Republic—political checks and social reforms—were insufficient to counteract the destabilizing forces introduced by unchecked military growth and the resulting wealth disparities. The collapse into civil war represents the logical conclusion of a system where institutional balance could not accommodate the profound social disruptions caused by imperial success."
}
```

On this smoke run `med_insulin` failed JSON parse twice and was written to `rejected.jsonl` as `{"stage": "pipeline", "doc_id": "med_insulin", "error": "Expecting ',' delimiter: line 10 column 1 (char 665)"}`.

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

From `optimsyn/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (first 2 of 3 fixture docs, 3 validation items, 1 refine round)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Per-doc rubric / QA / refine failures are logged and skipped. Exit code 1 if no QA is kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 seed docs, `max_docs: 2`, 3 validation items, TF-IDF influence proxy, one refine round). The paper optimizes rubrics with influence scores from a trained target model. To approximate that **synthesis** path (not GRPO / LoRA), do the following.

### 1. Prepare seeds and validation

Replace `documents.jsonl` with domain documents (`id`, `text`, optional `domain`). Replace `validation.jsonl` with held-out QA (`id`, `question`, optional `answer`). Full paper corpora are not shipped here.

### 2. Raise synthesis knobs

Create a new YAML (copy `quick.yaml`) and point paths at full inputs. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | large domain set | 3 mock docs, `max_docs: 2` |
| validation | held-out | 3 fixture QA items |
| influence | gradient / influence scores | TF-IDF cosine proxy |
| `refine_rounds` | multi | `1` |
| `influence_refine_threshold` | paper influence cutoff | `0.25` |
| `domain` | paper domain | `history` (doc `domain` overrides when set) |
| model | paper teacher | `qwen/qwen3.5-flash-02-23` |
| `workers` | multi | `1` (accepted; run is serial) |

Raise `max_docs` / `refine_rounds` and point `model` at a strong OpenAI-compatible endpoint. `reasoning` is validated but unused by this package’s chat calls.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- LoRA warmup, GRPO, and target-model training
- True influence / gradient scores
- Large domain seed sets and paper evals

Also known stand-ins vs the paper: TF-IDF cosine proxy; LLM rubric rewrite instead of GRPO; flash chat teacher.
