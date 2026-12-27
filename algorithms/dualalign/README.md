# dualalign

**Paper:** DualAlign: Generating Clinically Grounded Synthetic Data  
**Authors:** Rumeng Li, Xun Wang, Hong Yu (University of Massachusetts Amherst / VA Bedford Healthcare System / University of Massachusetts Lowell / Microsoft)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2509.10538](https://arxiv.org/abs/2509.10538)  
**GitHub:** none (the paper releases DualAlign-AD on Hugging Face; no public code URL is listed)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **DualAlign clinical-note synthesis** path. Given prevalence and lexicon tables, it samples personas, visit trajectories, and density-scaled keywords, generates SOAP-style notes, and keeps sentence-level symptom labels.

Stages:

1. **Load tables** — `tables.json` → `loaded_tables.json` with table keys and lexicon categories.
2. **Persona sampling** — sample `n_patients` personas from weighted age / sex / race tables and Bernoulli risk factors → `personas.jsonl`.
3. **Temporal alignment** — years come from `tables.years`. If `visits_per_patient` is `2`, the runner uses the first and last years; otherwise it uses the last `visits_per_patient` years, or all years if that count is at least the year list. Visit type is drawn from the early / mid / late window → `visits.jsonl`.
4. **Keyword sampling** — sample up to `keyword_cap` lexicon terms. Count is `round(window_base * density)`, at least 1 → `keyword_plans.jsonl`.
5. **Note generation** — prompt `prompts/generate_note.md` with persona, visit, stage, and keywords → `notes.jsonl`.
6. **Sentence annotation** — split notes into sentences, prompt `prompts/annotate.md`, and keep labels in `annotation_labels`. Drop sentences that start with care-plan verbs such as `continue`, `refer`, or `follow-up` → `annotations.jsonl` and `final.jsonl`.

It does **not** extract VA records, train Llama 3.1, or evaluate the gold AD test set.

## Example walkthrough (one primary-care note)

Real `quick.yaml` smoke run (`run-20261224-173040`). Personas, keywords, notes, and labels can vary across runs.

### 1. Load inputs

`tables.json` supplies age / sex / race weights, risk-factor prevalences, years `[-8, -4, -1]`, visit-type windows, a symptom lexicon, and the five annotation labels.

### 2–4. Personas, visits, keywords → `keyword_plans.jsonl`

```json
{
  "patient_id": "syn-1",
  "age": "79",
  "sex": "female",
  "race": "Black",
  "risk_factors": ["hypertension", "depression"]
}
```

`visits_per_patient: 2` scheduled years `-8` and `-1` for both patients and skipped `-4`. `syn-1` year `-8` keywords were `gait instability` and `apathy`. The year `-1` visit added `anxiety` and `misplacing items`.

### 5–6. Notes and labels → `final.jsonl`

Four notes were generated and annotated. 34 labeled sentences survived. One kept row:

```json
{
  "id": "note-1-1",
  "patient_id": "syn-1",
  "note_id": "note-1",
  "sentence": "Patient reports increasing \"clumsiness\" over the past 6 months, describing episodes of gait instability when turning quickly in her kitchen.",
  "label": "functional impairment",
  "year_to_dx": -8,
  "visit_type": "primary care"
}
```

`run_summary.json`: `"patients": 2`, `"visits": 4`, `"notes": 4`, `"final": 34`.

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

From `dualalign/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 patients → 4 visits → SOAP notes → sentence labels)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 patients, 2 visits each, `density: 2`, flash chat generator / annotator). The paper simulates 100 patients over a 10-year trajectory with a 5× keyword density and releases 233,014 labeled sentences. To approximate that **data-synthesis** path (not classifier training), do the following.

### 1. Prepare cohort tables

Replace `tables.json` with prevalence tables, visit windows, a clinician lexicon, and annotation labels. VA extracts are not shipped here.

### 2. Raise patient and visit counts

Create a new YAML (copy `quick.yaml`) and point `tables` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| patients | 100 | `2` |
| trajectory | 10 years to diagnosis | years `-8`, `-4`, `-1` with 2 visits |
| `density` | 5× | `2` |
| lexicon | 122 clinician terms | fixture lexicon |
| generator / annotator | LLM note writer and protocol annotator | `qwen/qwen3.5-flash-02-23` |

Raise `n_patients` and `visits_per_patient`. Point `model` at a strong clinical writer.

### 3. Prefer clinician review

This stand-in keeps LLM labels after a small care-plan filter. Paper annotation follows clinician protocols and expert review.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- VA cohort extraction
- DualAlign-AD release at 233k sentences
- Llama 3.1 symptom-classification training
- Distinct-n / Self-BLEU / expert evaluation

Also known stand-ins vs the paper: fixture prevalence tables; two visits instead of a full 10-year note calendar; flash chat generation and annotation; density `2` rather than `5`.
