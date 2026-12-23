# Webscale-RL

**Paper:** Webscale-RL: Automated Data Pipeline for Scaling RL Data to Pretraining Levels  
**Authors:** Zhepeng Cen, Haolin Chen, Shiyu Wang, Zuxin Liu, Zhiwei Liu, Jielin Qiu, Ding Zhao, Silvio Savarese, Caiming Xiong, Huan Wang, Weiran Yao (Salesforce AI Research / CMU)  
**arXiv:** [https://arxiv.org/abs/2510.06499](https://arxiv.org/abs/2510.06499)  
**GitHub:** [https://github.com/SalesforceAIResearch/PretrainRL-pipeline](https://github.com/SalesforceAIResearch/PretrainRL-pipeline)

## Pipeline description

This project implements the paper’s **Webscale-RL** data-generation recipe. Given pretraining-style documents, it filters low-quality material, classifies domain and personas, generates persona-conditioned verifiable QA with domain few-shot examples, checks correctness / context / leakage, and writes RL-ready JSONL.

Stages:

1. **Load seeds** — documents with `id`, `text`, optional `source`.
2. **Heuristic length filter** — keep texts with whitespace-token count > `min_tokens` (paper: 50).
3. **LLM material filter** — informative / self-contained / QA-extractable.
4. **Domain + persona identification** — one of 10 domains; up to N personas.
5. **QA generation** — persona-conditioned short verifiable answers with domain few-shots.
6. **Quality check** — `has_context`, `answer_correctness`, `info_leakage`.
7. **Emit** — `webscale_rl.jsonl` (+ `rejected.jsonl` when any row is dropped).

It does **not** run SFT/GRPO training, eval harnesses, full corpus downloads, or lm-eval decontamination.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `doc_wikipedia_duck_chief`. Intermediate fields like `model` / `generated_at` are omitted for brevity. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "doc_wikipedia_duck_chief",
  "source": "wikipedia",
  "text": "Armond Duck Chief is a Canadian singer and songwriter of country music, who was a Juno Award nominee for Aboriginal Album of the Year at the Juno Awards of 2016 for his album The One. A member of the Siksika Nation from Alberta, he released his debut album Country Groove in 2011. In addition to the Juno Award nomination, The One was a winner for Best Country Album, and Duck Chief for Best Songwriter, at the 2015 Indigenous Music Awards. His songs often draw on prairie life and First Nations storytelling traditions while staying within contemporary country arrangements."
}
```

The fixture also contains `doc_linux_serial_console` and `doc_photosynthesis_brief`. All three exceed `min_tokens: 50`.

### 2–3. Filter → identify

On this smoke run the material filter kept the Wikipedia page. Domain identification returned `Travel & Lifestyle` with personas `Music enthusiasts` and `Biography readers` (`max_personas: 2`).

### 4–6. Generate + check → `webscale_rl.jsonl`

```json
{
  "id": "doc_wikipedia_duck_chief__p1",
  "source_doc_id": "doc_wikipedia_duck_chief",
  "original_material": "Armond Duck Chief is a Canadian singer and songwriter of country music, who was a Juno Award nominee for Aboriginal Album of the Year at the Juno Awards of 2016 for his album The One. A member of the Siksika Nation from Alberta, he released his debut album Country Groove in 2011. In addition to the Juno Award nomination, The One was a winner for Best Country Album, and Duck Chief for Best Songwriter, at the 2015 Indigenous Music Awards. His songs often draw on prairie life and First Nations storytelling traditions while staying within contemporary country arrangements.",
  "domain": "Travel & Lifestyle",
  "persona": "Music enthusiasts",
  "question": "For which award category was Canadian country singer Armond Duck Chief nominated at the Juno Awards of 2016?",
  "answer": "Aboriginal Album of the Year"
}
```

```json
{
  "id": "doc_wikipedia_duck_chief__p2",
  "source_doc_id": "doc_wikipedia_duck_chief",
  "original_material": "Armond Duck Chief is a Canadian singer and songwriter of country music, who was a Juno Award nominee for Aboriginal Album of the Year at the Juno Awards of 2016 for his album The One. A member of the Siksika Nation from Alberta, he released his debut album Country Groove in 2011. In addition to the Juno Award nomination, The One was a winner for Best Country Album, and Duck Chief for Best Songwriter, at the 2015 Indigenous Music Awards. His songs often draw on prairie life and First Nations storytelling traditions while staying within contemporary country arrangements.",
  "domain": "Travel & Lifestyle",
  "persona": "Biography readers",
  "question": "For which album was Canadian singer Armond Duck Chief nominated for Aboriginal Album of the Year at the 2016 Juno Awards?",
  "answer": "The One"
}
```

This smoke run kept 6 QA rows (3 docs × 2 personas) and wrote no `rejected.jsonl` rows.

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

From `webscale_rl/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture docs → filter / identify / persona QA / checker)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, checker flags, …)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance and checker fields in JSONL outputs
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock docs, `max_personas: 2`, `num_fewshot: 1`, flash chat model). The paper scales Webscale-RL toward pretraining-sized RL corpora. To approximate that **data-generation** pipeline (not SFT / GRPO training or evals), do the following.

### 1. Prepare full source corpora

Replace `documents.jsonl` with large pretraining-style dumps (Wikipedia, how-tos, textbooks, MegaMath / Stack-style pages). Schema: `id`, `text`, optional `source`. Restore the upstream Salesforce domain few-shot JSONL files under `fewshot_dir`.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full corpora. Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| documents | DCLM / Wikipedia / MegaMath / Stack-v2 style dumps | 3 mock docs |
| `min_tokens` | 50 | already `50` |
| `max_personas` | up to 3 | `2` |
| `num_fewshot` | 2 | `1` |
| generator / checker | GPT-4.1 / GPT-4.1-mini class | `qwen/qwen3.5-flash-02-23` |
| `workers` | multi-process at scale | `1` |

Raise `max_personas`, `num_fewshot`, token budgets, and `workers`; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server with enough concurrency via `workers`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- SFT warm-up and GRPO training
- lm-eval-harness decontamination against eval benchmarks
- Full Salesforce few-shot library download and parquet flush
- Downstream RL eval harnesses

Also known stand-ins vs the paper: flash chat model + tiny persona / few-shot counts on the smoke fixture; truncated local few-shot JSONL files instead of the full upstream libraries.
