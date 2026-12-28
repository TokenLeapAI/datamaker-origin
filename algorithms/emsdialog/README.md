# emsdialog

**Paper:** EMSDialog: Synthetic Multi-person Emergency Medical Service Dialogue Generation from Electronic Patient Care Reports via Multi-LLM Agents  
**Authors:** Xueren Ge, Sahil Murtaza, Anthony Cortez, Homa Alemzadeh (University of Virginia)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2604.07549](https://arxiv.org/abs/2604.07549)  
**GitHub:** [https://github.com/UVA-DSA/EMSDialog](https://github.com/UVA-DSA/EMSDialog)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **EMSDialog** generation path. Given structured ePCRs, it extracts concepts and GCS, plans a topic-flow dialogue, generates a multi-speaker transcript, and refines it with concept, topic-flow, and style checks.

Stages:

1. **Load ePCRs** — keep rows with `case_id` and `Call Type`; render a prompt block from the official field names.
2. **Extract concepts and GCS** — parse structured fields, prompt NER over medic note / narrative / chief complaint, keep NER strings that appear in the ePCR, and choose the conscious (`GCS > 8`) or coma (`GCS ≤ 8`) topic-flow branch.
3. **Plan** — LLM planner proposes topic / evidence tuples; concept and topic-flow checkers critique; a reviser or deterministic topic repair runs if needed. Parse failure falls back to a canned topic list.
4. **Generate dialogue** — LLM dialoguer writes role / topic / utterance turns grounded in the plan; the same checkers can trigger one revise pass, then topic repair.
5. **Refine** — LLM refiner rewrites for style; concept, topic-flow, and style checkers run up to `max_iterations`; failed parses keep the generated dialogue.

It does **not** download the real ePCR corpus, run local Qwen3-32B, MedSpaCy / GatorTron, or train diagnosis models.

## Example walkthrough (one chest-pain ePCR)

Real `quick.yaml` smoke run (`run-20261224-182421`). Plans and turns can vary across runs.

### 1. Load inputs

The fixture has two synthetic ePCRs. `syn-001` is a conscious chest-pain case (`gcs_total: 15`).

```json
{
  "case_id": "syn-001",
  "Call Type": "Chest pain",
  "Chief Complaint": "Chest pain and shortness of breath",
  "Vital": "- pulse-96\n- resp-22\n- bp-148/90\n- spo2-94\n- glucose-118",
  "Narrative": "Unit 4 arrived to a conscious patient with chest pain for 25 minutes. GCS 15. 12-lead shows sinus tachycardia. Transported to County General.",
  "Protocols": "Chest Pain",
  "gcs_total": 15
}
```

### 2. Extract → `extracted_concepts.jsonl`

GCS 15 selected the `conscious` branch. Structured concepts included `Call Type: Chest pain`, vitals such as `pulse-96`, and `aspirin 324 mg chewed`. NER added grounded note concepts such as `chest pain`, `shortness of breath`, `diaphoretic`, and `sinus tachycardia`.

### 3–4. Plan and generate

The smoke plan for `syn-001` had 25 topic steps, starting at `Dispatch` and covering assessment, vitals, interventions, `Exit to Protocol`, `Reassessments`, and `Transport`. The first generated turns were:

```json
[
  {"idx": 1, "topic": "Dispatch", "role": "Dispatcher", "utterance": "Unit 4 responding to a chest pain call at the residence."},
  {"idx": 2, "topic": "Introduction", "role": "EMT", "utterance": "Hello, I am Alex, an EMT with the rescue squad."},
  {"idx": 4, "topic": "Chief Complaint", "role": "Patient", "utterance": "I have chest pain and shortness of breath that started about 25 minutes ago."}
]
```

### 5. Refine → `final.jsonl`

Both fixture cases survived refinement. The smoke `syn-001` dialogue had 46 turns. `min_turns` / `max_turns` are prompt hints, not a hard parser cap.

`run_summary.json`: `"loaded": 2`, `"final": 2`.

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

From `emsdialog/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 synthetic ePCRs → extract → plan → dialogue → refine)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 synthetic ePCRs, one critic / refine iteration, flash chat model). The paper generates 4,414 dialogues from real ePCRs with Qwen3-32B and up to 5 refinement iterations. To approximate that **generation** path (not diagnosis-model training), do the following.

### 1. Prepare ePCRs

Replace `epcrs.jsonl` with rows that use the official field names (`Call Type`, `Chief Complaint`, `Vital`, `Narrative`, `Protocols`, `Age`, `Gender`, optional `gcs_total`). Keep `topic_flow_rules.json` as the topic adjacency list. The real ePCR corpus is not shipped here. Official code is at [UVA-DSA/EMSDialog](https://github.com/UVA-DSA/EMSDialog).

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `epcrs` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| ePCRs | 4,414 filtered real reports | 2 synthetic fixtures |
| generator | Qwen3-32B | `qwen/qwen3.5-flash-02-23` |
| concept NER | MedSpaCy + QuickUMLS | LLM NER + string grounding |
| concept match | exact + GatorTron cosine ≥ 0.8 | exact match + at most `concept_verifier_limit` LLM rechecks |
| refine iterations | up to 5 | `max_iterations: 1` |
| topic flow | EMS topic graph, GCS branch | reconstructed adjacency list |

Raise `max_iterations` toward 5 and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong local or hosted generator

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Real ePCR download and filtering
- MedSpaCy / QuickUMLS extraction and GatorTron semantic matching
- Human EMS review and conversational diagnosis-model training

Also known stand-ins vs the paper: flash chat agents; LLM NER instead of MedSpaCy; a reconstructed topic-flow graph; prompt-level turn-count hints rather than a hard length filter.
