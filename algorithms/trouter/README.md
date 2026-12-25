# trouter

**Paper:** Task-Aware LLM Routing with Multi-Level Task-Profile-Guided Data Synthesis for Cold-Start Scenarios  
**Authors:** Hui Liu, Bin Zou, Kecheng Chen, Jie Liu, Wenya Wang, Haoliang Li (City University of Hong Kong / University of Hong Kong / Nanyang Technological University)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/less-and-less-bugs/ColdStartLLMRouter](https://github.com/less-and-less-bugs/ColdStartLLMRouter)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **task-profile-guided synthesis** path. Given seed domain descriptions, it expands a Domain → Subcategory → Difficulty taxonomy, critiques each node set, synthesizes QA pairs per difficulty profile, drops MiniLM near-duplicates, and attaches LLM-as-judge scores plus a token-cost stand-in.

Stages:

1. **Load** — `domains.jsonl` (`name`, `definition`, `example`); keep the first `max_domains` rows → `loaded_domains.jsonl`.
2. **Subcategory taxonomy** — prompt `prompts/subcategory.md` with `MAX_N = max_subcategories`. Parse `<node begin>` / `Subcategory` / `Definition` / `Example` blocks. Critique with `prompts/revise.md` then `prompts/choice.md` for up to `revise_rounds`.
3. **Difficulty taxonomy** — prompt `prompts/difficulty.md` per kept subcategory (`MAX_N = max_difficulty`), then the same revise / choice loop. Write `taxonomy.json` and flatten difficulty profiles.
4. **QA generation** — prompt `prompts/qa.md` with `N = qa_per_profile` for each profile → `qa_raw.jsonl` (`id` is `domain|subcategory|difficulty|i`).
5. **Near-duplicate filter** — compare questions with MiniLM cosine when `sentence-transformers` loads; otherwise token Jaccard. Drop a row if similarity **>** `sim_threshold` vs a kept question → `dedup_decisions.jsonl`, `qa_dedup.jsonl`.
6. **Judge + cost stand-in** — prompt `prompts/judge.md` (score in `[0, 1]`; parse failure → `0.0`). Cost is `max(1, word_count(question + answer)) / 100` → `final.jsonl`.

It does **not** train TRouter, run a candidate LLM pool, or evaluate Alpaca / GSM8K / SQuAD routing utility.

## Example walkthrough (Mathematics, one Basic QA)

Real `quick.yaml` smoke run (`run-20261222-105743`). Taxonomy nodes, QA text, and judge scores can vary across runs.

### 1. Load inputs

```json
{
  "name": "Mathematics",
  "definition": "Covers quantitative problem-solving tasks involving numbers, equations, logic, or formal systems, including arithmetic, algebra, calculus, and more.",
  "example": "What is the derivative of sin(x)?"
}
```

The fixture has two official-style seeds: Mathematics and Creative Writing.

### 2–3. Taxonomy → `taxonomy.json`

With `max_subcategories: 2` and `max_difficulty: 2`, Mathematics expanded to:

- **Abstract Computation and Simplification** → Basic, Intermediate
- **Conceptual Proof and Logic** → Basic, Intermediate

Creative Writing expanded to Prose Fiction Writing and Poetic Composition, each with Basic and Intermediate levels. This run wrote 8 difficulty profiles.

### 4. QA generation → `qa_raw.jsonl`

```json
{
  "id": "Mathematics|Abstract Computation and Simplification|Basic|1",
  "domain": "Mathematics",
  "subcategory": "Abstract Computation and Simplification",
  "difficulty": "Basic",
  "question": "Simplify the algebraic expression: 5x + 3y - 2x + 7y.",
  "answer": "3x + 10y"
}
```

`qa_per_profile: 2` asked for 16 pairs; this run parsed 15. Prose Fiction Writing / Basic kept one pair after parsing.

### 5. Near-dup → `qa_dedup.jsonl`

All 15 questions stayed below `sim_threshold: 0.9`.

### 6. Judge → `final.jsonl`

```json
{
  "id": "Mathematics|Abstract Computation and Simplification|Basic|1",
  "domain": "Mathematics",
  "subcategory": "Abstract Computation and Simplification",
  "difficulty": "Basic",
  "question": "Simplify the algebraic expression: 5x + 3y - 2x + 7y.",
  "answer": "3x + 10y",
  "performance": 1.0,
  "cost": 0.14,
  "model": "qwen/qwen3.5-flash-02-23"
}
```

`run_summary.json`: `"domains": 2`, `"profiles": 8`, `"qa_raw": 15`, `"final": 15`. A Creative Writing limerick item scored `0.5`.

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

From `trouter/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture domains → taxonomy → QA → MiniLM / Jaccard dedup → judge)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 mock domains, 2 subcategories, 2 difficulty levels, 2 QA pairs per profile, flash chat synthesizer / judge). The paper uses 10 domains, up to 10 subcategories and 5 difficulty levels, 40 QA pairs per profile, GPT-4.1 synthesis, and GPT-4.1-nano judging, then trains TRouter. To approximate that **data-generation** path (not router training or evals), do the following.

### 1. Prepare seed domain descriptions

Replace `domains.jsonl` with domain rows (`name`, `definition`, `example`). Full official seeds from [ColdStartLLMRouter](https://github.com/less-and-less-bugs/ColdStartLLMRouter) are not shipped here.

### 2. Raise taxonomy and generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full seed file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| domains | up to 10 | 2 mock seeds, `max_domains: 2` |
| `max_subcategories` | up to 10 | `2` |
| `max_difficulty` | up to 5 | `2` |
| `qa_per_profile` | 40 (batch size 8) | `2` |
| synthesizer | GPT-4.1 | `qwen/qwen3.5-flash-02-23` |
| judge | GPT-4.1-nano | same flash chat model |
| `sim_threshold` | MiniLM cosine `0.9` | `0.9` (MiniLM if installed, else Jaccard) |

Raise the three `max_*` caps and `qa_per_profile`. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer MiniLM for near-dup

Install `sentence-transformers` so near-dup uses `all-MiniLM-L6-v2` cosine, matching the paper / GitHub path. Without that package the runner falls back to token Jaccard.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Candidate-pool evaluation of each QA (Qwen / Gemini / Doubao cost and performance tuples)
- TRouter training (task recognition + metric prediction MLPs, KL regularization)
- Cold-start and in-domain routing evals on Alpaca, GSM8K, SQuAD, Multi-News
- Utility-sum comparisons against RouterDC, MetricRouter, FrugalGPT, and related baselines

Also known stand-ins vs the paper: flash chat for synthesis and judging; tiny taxonomy caps; token-count cost instead of measured model cost; MiniLM or Jaccard near-dup on the small fixture instead of batched sentence-transformer filtering over 17k pairs.
