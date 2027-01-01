# subpop

**Paper:** Language Model Fine-Tuning on Scaled Survey Data for Predicting Distributions of Public Opinions  
**Authors:** Joseph Suh, Erfan Jahanparast, Suhong Moon, Minwoo Kang, Serina Chang (UC Berkeley / Microsoft Research)  
**Venue:** ACL 2025

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s SubPOP survey-curation path. Given survey questions and respondent answers, it filters unusable items, refines question wording, aggregates weighted subpopulation response distributions, semantically deduplicates questions, splits ATP train vs GSS eval, and exports BIO-steered prompts with target probability vectors.

Stages:

1. **Load inputs** — `questions.jsonl` and `respondents.jsonl`.
2. **Filter** — drop questions with more than `max_options` non-`Refused` options, `redacted: true`, a `depends_on` value, a `partyln` qkey prefix, or an ATP wave in the paper’s prohibited / removed wave sets.
3. **Refine** — prompt `prompts/refine.txt` and parse `Refined question:`. On failure, keep the original wording or the raw model text.
4. **Aggregate** — for each kept question, attribute, and group, compute a respondent-weighted distribution over non-`Refused` options. Empty and refused answers are excluded from the normalized vector; refusal rate is stored separately.
5. **Dedup and split** — embed refined questions with `embed_model`. If embeddings fail, fall back to bag-of-words cosine. Drop a later question when similarity to an earlier kept question is `≥ dedup_threshold` (sample `0.87`). GSS rows go to `eval`; other surveys go to `train`. Distributions for dropped duplicate questions are omitted.
6. **Export** — write BIO-steered MCQ prompts and `output_dist` vectors → `final.jsonl`.

It does **not** download ATP / GSS dumps or fine-tune models with forward KL loss.

## Example walkthrough (question `ECON_W70`)

Real `quick.yaml` smoke run (`run-20261224-141301`). Refinements and embedding scores can vary across runs.

### 1–2. Load and filter

The fixture has 7 questions and 8 respondents. Filter kept `ECON_W70`, `CLIMATE_W70`, `CLIMATECOPY_W70`, and `GSS_TRUST`. It dropped `REDACT_W70` (`redacted`), `FOLLOW_W70` (`depends_on_prior`), and `MANYOPT_W70` (`too_many_options`).

```json
{
  "qkey": "ECON_W70",
  "survey": "ATP",
  "wave": 70,
  "question": "On a different subject… How would you rate economic conditions in this country today?",
  "options": ["Excellent", "Good", "Only fair", "Poor", "Refused"]
}
```

### 3–5. Refine, aggregate, dedup

`CLIMATE_W70` was rewritten from bracketed alternatives to “major threat or a minor threat”. Dedup scores on this run match bag-of-words cosine, so the embedding call fell back. `CLIMATECOPY_W70` was dropped as a duplicate of `CLIMATE_W70` (`score ≈ 0.982`). Three unique questions remained.

### 6. Export → `final.jsonl`

`ECON_W70` produced train rows for `SEX`, `AGE`, and `POLPARTY` groups. One Female row:

```json
{
  "qkey": "ECON_W70",
  "attribute": "SEX",
  "group": "Female",
  "input_prompt": "Below you will be asked to provide a short description of the sex you were assigned at birth and then answer some questions. Description: I identify as Female.\n\nOn a different subject… How would you rate economic conditions in this country today?\nA. Excellent\nB. Good\nC. Only fair\nD. Poor\nAnswer with the option letter only.",
  "output_dist": [0.0, 0.47727272727272724, 0.5227272727272726, 0.0],
  "options": ["Excellent", "Good", "Only fair", "Poor"],
  "split": "train",
  "survey": "ATP"
}
```

`GSS_TRUST` rows are marked `eval`.

`run_summary.json`: `"loaded_questions": 7`, `"kept_questions": 4`, `"unique_questions": 3`, `"final": 18`, `"train": 12`, `"eval": 6`.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

The refine stage needs chat. Dedup prefers the embeddings endpoint for `embed_model`.

## Run

From `subpop/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (7 questions + 8 respondents → filter → distributions → export)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (7 mock questions, 8 mock respondents, flash chat refiner). The paper builds SubPOP from ATP waves and GSS 2022: 3,362 questions and 70K subpopulation-response pairs. To approximate that **curation** path (not fine-tuning), do the following.

### 1. Prepare survey tables

Replace `questions.jsonl` and `respondents.jsonl` with ATP / GSS rows using the schemas in `data_docs/`. Full Pew / NORC dumps are not shipped here.

### 2. Raise coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| questions | ATP 61–132 excluding OpinionQA waves, plus GSS 2022 | 7 mock questions |
| refine | GPT-4o wording cleanup | `qwen/qwen3.5-flash-02-23` |
| `max_options` | 10 | `10` |
| attributes | paper demographic groups | `SEX`, `AGE`, `POLPARTY` |
| split | SubPOP-Train ATP; SubPOP-Eval GSS 2022 | GSS `eval`, all other surveys `train` |
| embeddings | `text-embedding-3-large`, cosine `0.87` | `openai/text-embedding-3-small`, fallback bag-of-words |
| training | forward KL on distribution vectors | export only |

Keep the paper wave exclusions. Point `model` at a strong refiner. Confirm `embed_model` is available on your endpoint.

### 3. Prefer official survey weights

This fixture uses small mock weights. Paper aggregation uses respondent weights for post-stratification.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- ATP / GSS download and license handling
- SubPOP-Train / SubPOP-Eval release
- Forward-KL fine-tuning
- Wasserstein evaluation against human distributions

Also known stand-ins vs the paper: mock survey rows; `text-embedding-3-small` or bag-of-words dedup after refinement; BIO-style first-person steering rather than the paper’s QA group-information fine-tune prompt; `Refused` stripped from exported distributions; smoke split that sends every non-GSS survey to train.
