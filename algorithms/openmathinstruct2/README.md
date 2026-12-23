# openmathinstruct2

**Paper:** OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data  
**Authors:** Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, Igor Gitman  
**arXiv:** [https://arxiv.org/abs/2410.01560](https://arxiv.org/abs/2410.01560)  
**GitHub:** [https://github.com/NVIDIA/NeMo-Skills](https://github.com/NVIDIA/NeMo-Skills)

## Pipeline description

This project implements an **OpenMathInstruct-2** stand-in for math instruction synthesis. Given seed problems and a tiny test bank, it writes a solution for each seed, then augments one new question per seed, decontaminates against the test bank, and majority-votes `n_solutions` solves.

Stages:

1. **Load inputs** — seed problems (`id`, `question`, `answer`) and test-bank questions (`id`, `question`).
2. **Solution augmentation** — LLM solves each seed (`prompts/solve.md`, temperature 0.2). Rows `{id: "{seed}_sol", question, solution, answer, source: "solution_aug"}` go to `kept.jsonl`. The seed’s gold `answer` is copied; it is not re-parsed from the solution.
3. **Question augmentation** — LLM writes one new word problem per seed (`prompts/aug_question.md`). If token Jaccard overlap with any test-bank question is `> 0.9`, drop with `reason: decontam`.
4. **Multi-solve + majority vote** — solve the new question `n_solutions` times (temperature 0.8). Parse `Final answer: …` (first token) or else the last number. If no answer parses, drop with `reason: no_answer`. Otherwise keep the majority answer and one matching solution (`id: "{seed}_new"`, `source: "question_aug"`).

It does **not** download MATH / GSM8K, run Llama-3.1-405B generation, apply the lm-sys / LLM paraphrase decontamination pipeline, or SFT / eval OpenMath2 models.

## Example walkthrough (one seed problem)

Below is one real path from `quick.yaml` for seed `s1`, plus the overlapping test-bank row `t1`. LLM solutions can vary across runs.

### 1. Load inputs

```json
{
  "id": "s1",
  "question": "Tom has 3 apples and buys 4 more. How many apples does he have?",
  "answer": "7"
}
```

```json
{
  "id": "t1",
  "question": "Tom has 3 apples and buys 4 more. How many apples does he have?"
}
```

### 2. Solution augmentation → `kept.jsonl`

```json
{
  "id": "s1_sol",
  "question": "Tom has 3 apples and buys 4 more. How many apples does he have?",
  "solution": "To find the total number of apples Tom has, we need to add the number of apples he started with to the number of apples he bought.\n\n1.  **Initial amount**: Tom starts with 3 apples.\n2.  **Added amount**: He buys 4 more apples.\n3.  **Calculation**: $3 + 4 = 7$.\n\nTom now has a total of 7 apples.\n\nFinal answer: 7",
  "answer": "7",
  "source": "solution_aug"
}
```

### 3–4. Question augmentation, decontam, majority vote → `kept.jsonl` / `filtered.jsonl`

On this smoke run the augmented `s1` problem was kept (it did not near-duplicate `t1`):

```json
{
  "id": "s1_new",
  "question": "Sarah has 5 pencils and buys 3 more. How many pencils does she have?",
  "solution": "To find the total number of pencils Sarah has, we need to add the number of pencils she started with to the number of pencils she bought.\n\n1.  **Initial amount**: Sarah starts with 5 pencils.\n2.  **Added amount**: She buys 3 more pencils.\n3.  **Calculation**: $5 + 3 = 8$.\n\nSarah now has a total of 8 pencils.\n\nFinal answer: 8",
  "answer": "8",
  "source": "question_aug"
}
```

This run wrote no `filtered.jsonl` rows. Drops would use `reason: decontam` or `reason: no_answer`. If nothing is kept, the run exits with code 1. Solution-aug always appends one kept row per seed, so an empty keep set only happens on an empty seed file.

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

From `openmathinstruct2/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 seed problems + 1 test-bank question; 3 solves per new question)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

There is no resume path: a new timestamped run directory is created each time.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 toy word problems, 1 test-bank row that copies `s1`, `n_solutions: 3`, flash chat model). The paper builds 14M question-solution pairs from MATH and GSM8K with Llama-3.1-405B-Instruct. To approximate that **data-generation** pipeline (not SFT or evals), do the following.

### 1. Prepare full seed and test corpora

Replace `seeds.jsonl` with MATH / GSM8K training questions (schema: `id`, `question`, `answer`). Replace `test_bank.jsonl` with evaluation questions to decontaminate against (schema: `id`, `question`).

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | MATH + GSM8K train | 2 toy problems |
| generator | Llama-3.1-405B-Instruct | `qwen/qwen3.5-flash-02-23` |
| question aug | few-shot similar problems; nucleus sampling | one zero-shot rewrite per seed |
| decontam | embedding top-k + LLM paraphrase checks | token Jaccard `> 0.9` vs `test_bank` |
| solutions per new question | 32 at temperature 0.7 | `n_solutions: 3` at temperature 0.8 |
| majority filter | paper ablation; threshold 0 in the final set | keep any parsed majority |

Raise `n_solutions` toward 32 and point `model` at a strong OpenAI-compatible math endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server with a math-capable model.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full MATH / GSM8K download and few-shot question-aug prompts
- 32-sample solution augmentation on original train questions with answer matching
- lm-sys / Sentence-Transformer + Llama-3.1-405B paraphrase decontamination
- SFT of Llama-3.1-8B / 70B and MATH / GSM8K / AMC / AIME evals
- Fair-downsampled 1M / 2M / 5M dataset splits

Also known stand-ins vs the paper: flash chat model; one new question per seed; Jaccard decontam instead of LLM paraphrase detection; majority vote over 3 solves; seed `answer` copied rather than filtered against generated solutions.
