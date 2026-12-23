# llm_care

**Paper:** Critic–Adviser–Reviser Cyclic Refinement: Towards High-Quality EMR Corpus Generation with LLMs  
**Authors:** Chen Ning, Xien Liu, Chenwei Yan, Xiao Zhang, Xinxin You, Yuxuan Zhou, Xiangling Fu, Ji Wu (Tsinghua University and collaborators)  
**arXiv / OpenReview:** [https://openreview.net/forum?id=7y11BdJIOp](https://openreview.net/forum?id=7y11BdJIOp)  
**GitHub:** [https://github.com/THUMLP/LLM-CARe](https://github.com/THUMLP/LLM-CARe)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **LLM-CARe** synthetic EMR path. Given a condition id, demographic reference targets, and section completeness criteria, an LLM generates draft records, a corpus-level sex/age nudge rewrites `patient_info` when needed, then section-level Critic → Adviser → Reviser cycles try to satisfy completeness criteria.

Stages:

1. **Load** — `conditions.json`, `ref_targets.json`, `criteria.json` (first `max_criteria` pairs).
2. **Generate drafts** — `n_drafts` calls to `prompts/generator.md` with `{condition}`; parse six required EMR string fields into `drafts.jsonl` (`stage: draft`).
3. **Corpus demographic nudge** — compare parsed sex/age against `ref_targets`; if feedback is non-empty, call `prompts/corpus_reviser.md` and append `stage: corpus_revised`.
4. **Section Critic–Adviser–Reviser** — for each draft, each of `max_refine_rounds`, each kept criterion: Critic JSON `meets_requirement`; if false, Adviser names a field and a suggestion, Reviser patches that field. Write `critiques.jsonl`.
5. **Emit kept EMR** — `kept.jsonl` rows with `i`, `condition_id`, `condition`, and the refined `emr`.

It does **not** run local vLLM, corpus knowledge-coverage planning, document-level correctness / consistency CARE, or Qwen2.5-32B judges. The paper’s backbone is Qwen2.5-7B-Instruct.

## Example walkthrough (one condition)

Below is one real path from `quick.yaml` for condition `I63.900`. LLM EMR text can vary across runs.

### 1. Load inputs

`conditions.json`:

```json
{
  "I63.900": "Cerebral infarction"
}
```

`ref_targets.json` for that id:

```json
{
  "sex": {"male": 0.6, "female": 0.4},
  "age_bins": {"40-49": 0.3, "50-59": 0.4, "60-69": 0.3}
}
```

First of the three criteria used (`max_criteria: 3`):

```json
["chief_complaint", "Includes at least one of the following: symptom, examination result, or disease name."]
```

### 2. Draft → `drafts.jsonl`

```json
{
  "i": 0,
  "stage": "draft",
  "emr": {
    "patient_info": "Male, 65 years old",
    "chief_complaint": "Sudden onset of right-sided limb weakness and slurred speech for 4 hours.",
    "history_of_present_illness": "The patient experienced sudden right hemiparesis and dysarthria while at rest. Symptoms persisted without improvement over the next few hours, leading to emergency admission. Neurological examination confirmed right-sided motor deficit (grade 3) and expressive aphasia. No history of recent trauma or seizures was reported.",
    "hospital_course": "Upon admission, a non-contrast CT scan ruled out hemorrhage. MRI confirmed acute cerebral infarction in the left middle cerebral artery territory. The patient received intravenous thrombolysis within the therapeutic window and was started on antiplatelet therapy, statins, and blood pressure management. Vital signs stabilized, and neurological deficits showed slight improvement by discharge.",
    "discharge_diagnosis": "Cerebral infarction",
    "discharge_instructions": "Continue taking aspirin 100mg daily, atorvastatin 20mg nightly, and enalapril 10mg daily as prescribed. Monitor blood pressure twice daily and attend follow-up appointments with neurology in two weeks. Seek immediate medical attention if symptoms such as new weakness, speech difficulty, or severe headache recur."
  }
}
```

### 3. Corpus nudge → `drafts.jsonl` (only if feedback is non-empty)

On this smoke run both drafts were `Male, 65 years old`, so the allocator asked to revise demographics:

```json
{
  "i": 0,
  "stage": "corpus_revised",
  "feedback": "Please modify the gender to female; Please add the age 52",
  "emr": {
    "patient_info": "Female, 52 years old",
    "chief_complaint": "Sudden onset of right-sided limb weakness and slurred speech for 4 hours.",
    "history_of_present_illness": "The patient experienced sudden right hemiparesis and dysarthria while at rest. Symptoms persisted without improvement over the next few hours, leading to emergency admission. Neurological examination confirmed right-sided motor deficit (grade 3) and expressive aphasia. No history of recent trauma or seizures was reported.",
    "hospital_course": "Upon admission, a non-contrast CT scan ruled out hemorrhage. MRI confirmed acute cerebral infarction in the left middle cerebral artery territory. The patient received intravenous thrombolysis within the therapeutic window and was started on antiplatelet therapy, statins, and blood pressure management. Vital signs stabilized, and neurological deficits showed slight improvement by discharge.",
    "discharge_diagnosis": "Cerebral infarction",
    "discharge_instructions": "Continue taking aspirin 100mg daily, atorvastatin 20mg nightly, and enalapril 10mg daily as prescribed. Monitor blood pressure twice daily and attend follow-up appointments with neurology in two weeks. Seek immediate medical attention if symptoms such as new weakness, speech difficulty, or severe headache recur."
  }
}
```

Feedback strings come from the sex/age allocator (`Add sex male` / `Add sex female` / `Please modify the gender to female` / `Please add the age <n>`). Missing ages use the densest `age_bins` key plus 2.

### 4. Section refine → `critiques.jsonl`

Critic row:

```json
{
  "i": 0,
  "field": "chief_complaint",
  "requirement": "Includes at least one of the following: symptom, examination result, or disease name.",
  "critic": {"meets_requirement": true}
}
```

On this smoke run every critic returned `meets_requirement: true`, so no adviser / reviser rows were written. If the critic is false, a second row records adviser + patch.

### 5. Keep → `kept.jsonl`

```json
{
  "i": 0,
  "condition_id": "I63.900",
  "condition": "Cerebral infarction",
  "emr": {
    "patient_info": "Female, 52 years old",
    "chief_complaint": "Sudden onset of right-sided limb weakness and slurred speech for 4 hours.",
    "history_of_present_illness": "The patient experienced sudden right hemiparesis and dysarthria while at rest. Symptoms persisted without improvement over the next few hours, leading to emergency admission. Neurological examination confirmed right-sided motor deficit (grade 3) and expressive aphasia. No history of recent trauma or seizures was reported.",
    "hospital_course": "Upon admission, a non-contrast CT scan ruled out hemorrhage. MRI confirmed acute cerebral infarction in the left middle cerebral artery territory. The patient received intravenous thrombolysis within the therapeutic window and was started on antiplatelet therapy, statins, and blood pressure management. Vital signs stabilized, and neurological deficits showed slight improvement by discharge.",
    "discharge_diagnosis": "Cerebral infarction",
    "discharge_instructions": "Continue taking aspirin 100mg daily, atorvastatin 20mg nightly, and enalapril 10mg daily as prescribed. Monitor blood pressure twice daily and attend follow-up appointments with neurology in two weeks. Seek immediate medical attention if symptoms such as new weakness, speech difficulty, or severe headache recur."
  }
}
```

`quick.yaml` asks for `n_drafts: 2`. Per-draft refine failures are logged; drafts may still be kept.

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

From `llm_care/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (condition I63.900 → 2 drafts → corpus nudge → 1 section round on 3 criteria)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (`n_drafts: 2`, `max_criteria: 3`, `max_refine_rounds: 1`, one ICD-style condition). The paper generates records for 302 diseases from a 192k real-EMR study set, with two Critic–Adviser–Reviser cycles per stage. To approximate that **generation** path (not downstream diagnosis evals), do the following.

### 1. Prepare condition, demographic, and criterion files

Replace `conditions.json` with the disease-id → diagnosis-name map you want to synthesize. Replace `ref_targets.json` with per-condition sex ratios and age-bin masses. Replace `criteria.json` with the full completeness (and, if you extend the runner, consistency / correctness) suites. Full paper EMR tables are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point the three input paths at the full files. Set `condition_id` to each target disease (the runner processes one condition per invocation).

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| drafts | large per-disease set matching the real test distribution | `n_drafts: 2` |
| criteria | full completeness / consistency / correctness suites | `max_criteria: 3` (section completeness only) |
| refine rounds | 2 cycles per stage | `max_refine_rounds: 1` |
| corpus critic | demographic typicality + knowledge coverage | sex/age allocator stand-in |
| model | Qwen2.5-7B-Instruct via vLLM | `qwen/qwen3.5-flash-02-23` |

Raise `n_drafts`, `max_criteria`, and `max_refine_rounds`; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Document-level medical correctness and context-consistency CARE
- Corpus knowledge-coverage critic over symptoms / exams / treatments
- Local vLLM serving and Qwen2.5-32B quality judges
- Fine-tuning Qwen2.5-0.5B-Instruct and diagnosis-prediction evals on real held-out EMRs
- The 192k-record hospital dataset

Also known stand-ins vs the paper: flash chat model; corpus stage is a sex/age string nudge rather than a full distributional Critic–Adviser–Reviser loop; section stage uses the first `max_criteria` completeness items only.
