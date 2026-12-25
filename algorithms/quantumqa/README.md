# quantumqa

**Paper:** QuantumQA: Enhancing Scientific Reasoning via Physics-Consistent Dataset and Verification-Aware Reinforcement Learning  
**Authors:** Songxin Qu, Tai-Ping Sun, Yun-Jie Wang, Huan-Yu Liu, Cheng Xue, Xiao-Fan Xu, Han Fang, Yang Yang, Yu-Chun Wu, Guo-Ping Guo, Zhao-Yun Chen (USTC / Hefei Comprehensive National Science Center / Anhui University / NUS)  
**Venue:** ACL 2026  
**GitHub:** none (the paper plans to release the QUANTUM QA dataset under CC-BY-NC-4.0; no public code URL is listed)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **QuantumQA data synthesis** path. Given source notes, it extracts theorem seeds, decomposes topics, generates five task types, injects CoT only for Problem Solving, verifies with a Scientific Execution Suite stand-in plus an LLM critic, filters PII and near-duplicates, and runs a HITL stand-in with one regeneration round when the error rate exceeds `hitl_tau`.

Stages:

1. **Load** — `sources.jsonl`; snapshot to `loaded_sources.jsonl`.
2. **Seed extraction + dedup** — prompt `prompts/extract_seeds.md`. Keep rows with a non-empty `theorem`. Drop later seeds whose `text` token cosine is **>** `dedup_cosine`.
3. **Topic decomposition + dedup** — prompt `prompts/decompose.md` with `K = topics_per_seed`. Dedup topic strings the same way.
4. **Task-adaptive QA generation** — emit one item for each of Multiple Choice, True/False, Fill-in-the-Blank, Short Answer, and Problem Solving, cycling topics with `i % len(topics)`. Prompt `prompts/generate_qa.md`. Drop items missing question or answer.
5. **Adaptive CoT** — prompt `prompts/inject_cot.md`. Keep a `<think>` trace only when `data_type == "Problem Solving"`; otherwise write `cot: ""`. If Problem Solving lacks `<think>`, fall back to wrapping the answer.
6. **Hybrid verification** — `lib/ses.py` rule / SymPy stand-in plus `prompts/critic.md`. Keep a sample only if SES `pass` and critic `PASS`.
7. **PII + semantic dedup** — drop emails or US-style phones; drop later questions with token cosine **>** `dedup_cosine`.
8. **HITL stand-in + optional regenerate** — prompt `prompts/hitl.md`. Keep PASS items. If the FAIL rate is **>** `hitl_tau`, regenerate each failed item once, then re-run CoT, SES, critic, PII, and HITL.

It does **not** digitize Griffiths or Nielsen & Chuang, train VRM / SFT / RLVR, or evaluate SUPER GPQA / PHYSICS.

## Example walkthrough (one infinite-well multiple-choice item)

Real `quick.yaml` smoke run (`run-20261222-214734`). Extracted seeds, generated QA, and HITL decisions can vary across runs.

### 1. Load inputs

```json
{
  "id": "src-well",
  "source": "intro-qm-notes",
  "text": "A particle confined to a one-dimensional infinite square well of width L has stationary-state energies E_n = n^2 pi^2 hbar^2 / (2 m L^2). The quantum number n is a positive integer starting at 1. The n=0 case is forbidden because it would give a vanishing wavefunction and zero kinetic energy, contradicting the uncertainty principle."
}
```

The fixture has three short original notes: infinite square well, harmonic oscillator, and qubit normalization / measurement.

### 2. Seeds → `seeds.jsonl`

Six theorem seeds survived extraction and cosine dedup, two per source. One well seed:

```json
{
  "id": "src-well-seed-1",
  "source_id": "src-well",
  "theorem": "Energy Quantization in a One-Dimensional Infinite Square Well",
  "principle": "The energy levels of a confined particle are discrete and proportional to the square of the quantum number n, with no zero-energy ground state allowed."
}
```

### 3. Topics → `topics.jsonl`

`topics_per_seed: 1` wrote six topics. This run used five of them because the generator emits one item per task type.

### 4–5. Generate + CoT → `qa_cot.jsonl`

Five items were generated (`q-01` … `q-05`). Only Problem Solving kept a trace:

```json
{
  "id": "q-01",
  "data_type": "Multiple Choice",
  "question": "Consider a particle of mass $m$ confined in a one-dimensional infinite square well of width $L$. ... If the width of the well is doubled ($L \\to 2L$) ... how does the ground state energy ($n=1$) change?",
  "options": {"A": "The energy doubles.", "B": "The energy remains unchanged.", "C": "The energy becomes one-fourth of its original value.", "D": "The energy becomes one-half of its original value."},
  "answer": "C",
  "cot": ""
}
```

`q-05` (Problem Solving) kept a `<think>` derivation of qubit normalization.

### 6–7. Verify + filter → `verified.jsonl` / `deduped.jsonl`

All five items passed SES (`Corr Pass|Phys Pass`) and the critic. No PII or question near-dups were dropped.

### 8. HITL → `final.jsonl`

HITL passed `q-01`, `q-03`, `q-04`, and `q-05`. `q-02` (True/False) failed. Error rate `0.2` exceeded `hitl_tau: 0.05`, so the runner regenerated `q-02-r`, which then passed.

Kept ids: `q-01`, `q-03`, `q-04`, `q-05`, `q-02-r`. `run_summary.json`: `"seeds": 6`, `"topics": 6`, `"qa_raw": 5`, `"final": 5`, `"hitl_error_rate": 0.2`.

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

From `quantumqa/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 QM/QI notes → seeds → 5 task types → SES / critic / HITL)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If seed extraction, topic decomposition, or `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock notes, 1 topic per seed, 5 generated items, flash chat generator / critic / HITL, regex SES). The paper digitizes two textbooks, generates with an ensemble (DeepSeek-V3, Qwen3-Max, ChatGPT-5), verifies with SymPy / Qutip plus an LLM critic, audits with domain experts, and keeps 92,749 samples. To approximate that **data-generation** path (not VRM / RLVR training or evals), do the following.

### 1. Prepare source notes

Replace `sources.jsonl` with textbook-style passages (`id`, `source`, `text`). Full Griffiths / Nielsen & Chuang dumps and the 92k dataset are not shipped here.

### 2. Raise topic and generation coverage

Create a new YAML (copy `quick.yaml`) and point `sources` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| sources | Griffiths + Nielsen & Chuang | 3 mock notes |
| seed / topic model | DeepSeek-V3 | `qwen/qwen3.5-flash-02-23` |
| generators | DeepSeek-V3, Qwen3-Max, ChatGPT-5 | same flash chat model |
| `topics_per_seed` | decompose seeds into sub-topics | `1` |
| QA coverage | 92,749 kept samples | 5 task types on the fixture |
| `dedup_cosine` | BERT cosine `0.85` | token cosine `0.85` |
| `hitl_tau` | expert error rate `> 5%` | LLM HITL stand-in `0.05` |
| SES | SymPy + Qutip physics checks | regex / tiny SymPy stand-in |

Raise `topics_per_seed` if you want more topics than the five smoke task types. Point `model` at a strong science-capable endpoint. Generation currently emits **one item per task type per run**, cycling topics; scale the corpus and rerun, or wrap the generator, if you need paper-scale item counts.

### 3. Prefer real expert audit

The HITL stage is an LLM stand-in. Paper Layer 2 is stratified expert review; rejected batches are regenerated after prompt repair.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Textbook OCR / digitization
- Ensemble generation at 92k scale
- Full SES with Qutip unitarity / uncertainty checks
- Human expert HITL
- VRM training, SFT, and RLVR (PPO / GRPO)
- QUANTUM QA test split, SUPER GPQA, and PHYSICS evals

Also known stand-ins vs the paper: flash chat for every LLM role; token cosine instead of BERT dedup; five generated items per smoke run; LLM HITL instead of domain experts; SES rules that check a few canned physics patterns rather than executing arbitrary derivations.
