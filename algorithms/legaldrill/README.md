# legaldrill

**Paper:** LegalDrill: Diagnosis-Driven Synthesis for Legal Reasoning in Small Language Models  
**Authors:** Tianchun Li, Haochen Liu, Vishwa Pardeshi, Xingchen Wang, Tianci Liu, Huijun Zhao, Wei Fan, Jing Gao (Purdue University / Fidelity Investments)  
**Venue:** ACL 2026 (Industry Track)  
**arXiv:** [https://arxiv.org/abs/2604.23809](https://arxiv.org/abs/2604.23809)  
**GitHub:** none (no public code URL is listed)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **LegalDrill diagnosis-driven preference synthesis** path. Given Yes/No legal items, it retrieves long-document snippets when needed, explores with a student-style CoT, builds an error-instruction bank, synthesizes rejected / chosen pairs, and keeps pairs whose Difficulty Score exceeds `tau`. Verification uses the same chat model as generation, not student log-probabilities.

Stages:

1. **Load and preprocess** — `legal_qa.jsonl`. Keep items with a Yes/No gold label and a contract, context, snippets, or document. Long documents are split and the top `snippet_top_k` snippets by token overlap become the contract → `loaded.jsonl` and `contexts.jsonl`.
2. **Exploration** — prompt `prompts/student.md` at `student_temperature`. Extract `Final Answer: Yes|No` → `exploration.jsonl`.
3. **Diagnosis and error bank** — prompt `prompts/audit.md` with the legal error taxonomy. Keep every non-empty reproduction instruction, Jaccard-dedup at `0.85`, and fall back to one taxonomy instruction if the bank is empty → `diagnoses.jsonl` and `error_bank.jsonl`. `context_agnostic` is recorded but does not drop bank rows.
4. **Targeted generation** — for each context, sample `k` bank instructions. Prompt `prompts/rejected.md` until the rejected answer is the opposite of gold (up to 2 tries), then prompt `prompts/chosen.md` until the chosen answer matches gold (up to 2 tries). Drop empty or polarity-mismatched pairs → `pairs_raw.jsonl`.
5. **Self-reflective verification** — prompt `prompts/verify.md` on chosen and rejected traces. Convert the JSON label / confidence into a correctness score. Difficulty is `s_rejected - s_chosen`. Keep pairs with Difficulty **>** `tau`. If none survive, keep the max-Difficulty pair as a fallback → `scores.jsonl`, `filter_decisions.jsonl`, and `final.jsonl`.

It does **not** train Qwen3-0.6B / 1.7B with SFT or DPO, or evaluate LegalBench / proprietary POA-Trust sets.

## Example walkthrough (one MAC-address policy item)

Real `quick.yaml` smoke run (`run-20261224-171202`). Student answers, bank instructions, and Difficulty Scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "consumer-qa-1",
  "task": "consumer_qa",
  "question": "Does the policy describe collection of the user's MAC address by ad networks, analytics services, or other third parties?",
  "ground_truth": "Yes"
}
```

The fixture has four items. `poa-long-1` is a multi-article document; the runner kept five retrieved snippets as the contract.

### 2–3. Explore and diagnose → `error_bank.jsonl`

The student answered `No` on `consumer-qa-1` and matched gold on the other three items. The audit still wrote a reproduction instruction for every item. Four bank rows survived Jaccard dedup.

### 4–5. Preference pairs and verification → `final.jsonl`

`k: 2` attempted eight pairs. Two polarity mismatches were dropped (`consumer-qa-1-k2`, `privacy-ent-1-k1`), leaving six scored pairs. No Difficulty Score exceeded `tau: 0.0`, so the runner kept the max-DS fallback `consumer-qa-1-k1` (`difficulty ≈ -0.10`):

```json
{
  "id": "consumer-qa-1-k1",
  "source_id": "consumer-qa-1",
  "task": "consumer_qa",
  "ground_truth": "Yes",
  "error_types": ["Logical leap"],
  "s_chosen": 0.15,
  "s_rejected": 0.05,
  "difficulty": -0.1
}
```

`run_summary.json`: `"loaded": 4`, `"contexts": 4`, `"error_bank": 4`, `"pairs_raw": 6`, `"kept": 1`.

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

From `legaldrill/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 legal items → explore → error bank → k=2 pairs → Difficulty filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock Yes/No items, `k: 2`, flash chat for student / audit / teacher / verifier). The paper explores with Qwen3-0.6B / 1.7B, audits and teaches with Qwen3-30B-A3B-Instruct or GPT-4o, and keeps pairs whose student Difficulty Score is positive. To approximate that **data-synthesis** path (not SFT / DPO), do the following.

### 1. Prepare legal items

Replace `legal_qa.jsonl` with Yes/No items (`id`, `question`, `ground_truth`, and `contract` or `document`). Full LegalBench and proprietary POA / Trust dumps are not shipped here.

### 2. Raise expansion and keep a real student scorer

Create a new YAML (copy `quick.yaml`) and point `items` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| items | LegalBench + POA / Trust | 4 mock items |
| student | Qwen3-0.6B / 1.7B | `qwen/qwen3.5-flash-02-23` |
| audit / teacher | Qwen3-30B-A3B-Instruct or GPT-4o | same flash chat model |
| `k` | expansion ratio, best around `16` | `2` |
| `tau` | keep `DS > 0` | `0.0` |
| verifier | student forced-choice probabilities | LLM JSON label + confidence |

Raise `k`. Point student exploration at a small model if you have one; this runner still uses one `model` for every role.

### 3. Prefer student probabilities

Paper Difficulty uses the student model’s forced-choice probabilities. This stand-in asks the same chat model to emit `label` and `confidence`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Iterative student updates between synthesis rounds
- SFT cold start and DPO
- LegalBench, POA, and Trust evaluation
- Judge-accuracy scoring with Qwen3-8B

Also known stand-ins vs the paper: one flash chat model for every role; LLM verification instead of student log-probabilities; a max-Difficulty fallback when no pair exceeds `tau`; `context_agnostic` is logged but unused as a bank filter.
