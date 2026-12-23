# swallow_rewrite

**Paper:** Rewriting Pre-Training Data Boosts LLM Performance in Math and Code  
**Authors:** Kazuki Fujii, Yukito Tajima, Sakae Mizuki, Masaki Kawamura, Hinari Shimada, Taihei Shiotani, Koshiro Saito, Masanari Oi, Taishi Nakamura, Takumi Okamoto, Shigeki Ishida, Kakeru Hattori, Youmi Ma, Hiroya Takamura, Rio Yokota, Jun Sakuma, Naoaki Okazaki (Institute of Science Tokyo / AIST)  
**arXiv:** [https://arxiv.org/abs/2505.02881](https://arxiv.org/abs/2505.02881)  
**GitHub:** [https://github.com/rioyokotalab/swallow-code-math](https://github.com/rioyokotalab/swallow-code-math)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **SwallowCode** and **SwallowMath** transform-and-retain rewrite paths. Code rows are syntax-checked, style-scored, rewritten with SGCR then SCOR, and decontaminated; math rows are boilerplate-cleaned and rewritten into step-by-step text, then decontaminated.

Stages:

1. **Load** — `code_docs.jsonl` (first `max_code`), `math_docs.jsonl` (first `max_math`), `decontam_refs.jsonl`.
2. **Code syntax filter** — `compile()`; failures go to `filtered.jsonl` with `reason: syntax`.
3. **Style score stand-in** — heuristic 0–10 score. Rows below `min_pylint_score` are logged as `LOW-SCORE` and still rewritten (transform-and-retain). `use_pylint` is loaded but unused.
4. **SGCR** — `prompts/sgcr.md`; parse `### Evaluation:` and a Python fence. Write `sgcr.jsonl`.
5. **SCOR** — `prompts/scor.md` on the SGCR code; extract a Python fence; drop empty / syntax-invalid rewrites (`scor_syntax`).
6. **Code decontam + keep** — drop if token Jaccard vs any decontam ref is `≥ decontam_jaccard`. Survivors go to `scor.jsonl` and `kept.jsonl` (`domain: code`).
7. **Math rewrite + decontam** — `prompts/math_rewrite.md`; empty rewrites are filtered; same Jaccard decontam; survivors go to `math_rewritten.jsonl` and `kept.jsonl` (`domain: math`).

It does **not** process The-Stack-v2 / FineMath-4+ at scale, run pylint, call Llama-3.3-70B-Instruct, or continual-pretrain Llama-3.1-8B.

## Example walkthrough (one code doc, one math doc)

Below are real fixtures from `quick.yaml`. Syntax filtering is deterministic. LLM rewrites can vary across runs.

### 1. Load inputs

```json
{
  "id": "fib_ok",
  "domain": "code",
  "text": "def f(n):\n  a=0\n  b=1\n  for i in range(n):\n    a,b=b,a+b\n  return a\n"
}
```

```json
{
  "id": "syntax_bad",
  "domain": "code",
  "text": "def broken(\n  return 1\n"
}
```

```json
{
  "id": "sum_boilerplate",
  "domain": "math",
  "text": "Glassdoor Interview Question posted Feb 11, 2010 | Privacy Policy | Footer\n# What is the sum of 1-40?\nWe can use N*(N+1)/2 so 40*41/2=820\nblue on Mar 21, 2010 commented."
}
```

`syntax_bad` is written to `filtered.jsonl` as `{"id": "syntax_bad", "reason": "syntax"}` before any LLM call.

### 2. SGCR → `sgcr.jsonl`

```json
{
  "id": "fib_ok",
  "evaluation_score": 3.0,
  "improved_code": "def fibonacci(n: int) -> int:\n    \"\"\"\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    The Fibonacci sequence is defined as:\n        F(0) = 0\n        F(1) = 1\n        F(n) = F(n-1) + F(n-2) for n > 1\n\n    Args:\n        n (int): The index in the Fibonacci sequence (must be non-negative).\n\n    Returns:\n        int: The nth Fibonacci number.\n\n    Raises:\n        ValueError: If n is negative.\n\n    Examples:\n        >>> fibonacci(0)\n        0\n        >>> fibonacci(1)\n        1\n        >>> fibonacci(10)\n        55\n    \"\"\"\n    if n < 0:\n        raise ValueError(\"Input must be a non-negative integer.\")\n\n    prev, curr = 0, 1\n    for _ in range(n):\n        prev, curr = curr, prev + curr\n    return prev"
}
```

`evaluation_score` is `-1.0` if `### Evaluation:` is missing.

### 3. SCOR → `scor.jsonl`

```json
{
  "id": "fib_ok",
  "code": "def fibonacci(n: int) -> int:\n    \"\"\"\n    Calculate the nth Fibonacci number using an efficient iterative approach.\n\n    The Fibonacci sequence is defined as:\n        F(0) = 0\n        F(1) = 1\n        F(n) = F(n-1) + F(n-2) for n > 1\n\n    This implementation uses constant space and linear time complexity O(n).\n\n    Args:\n        n (int): The index in the Fibonacci sequence (must be non-negative).\n\n    Returns:\n        int: The nth Fibonacci number.\n\n    Raises:\n        ValueError: If n is negative.\n\n    Examples:\n        >>> fibonacci(0)\n        0\n        >>> fibonacci(1)\n        1\n        >>> fibonacci(10)\n        55\n        >>> fibonacci(20)\n        6765\n    \"\"\"\n    if n < 0:\n        raise ValueError(\"Input must be a non-negative integer.\")\n\n    previous, current = 0, 1\n    for _ in range(n):\n        previous, current = current, previous + current\n    return previous"
}
```

### 4. Math rewrite → `math_rewritten.jsonl`

```json
{
  "id": "sum_boilerplate",
  "text": "**Question:** What is the sum of integers from 1 to 40?\n\n**Solution:**\nTo find the sum of consecutive integers from 1 to $n$, we use the arithmetic series formula:\n$$S_n = \\frac{n(n+1)}{2}$$\n\nHere, $n = 40$.\n\n**Step-by-Step Calculation:**\n1.  Substitute $n = 40$ into the formula:\n    $$S_{40} = \\frac{40(40 + 1)}{2}$$\n\n2.  Add the numbers inside the parentheses:\n    $$S_{40} = \\frac{40 \\times 41}{2}$$\n\n3.  Multiply the numerator:\n    $$40 \\times 41 = 1640$$\n\n4.  Divide by 2:\n    $$\\frac{1640}{2} = 820$$\n\nAlternatively, you can divide 40 by 2 first:\n$$20 \\times 41 = 820$$\n\n**Answer:** The sum of integers from 1 to 40 is **820**."
}
```

### 5. Keep → `kept.jsonl`

Code keep copies the SCOR `code` into `text`. Math keep copies the rewrite:

```json
{
  "id": "fib_ok",
  "domain": "code",
  "text": "def fibonacci(n: int) -> int:\n    \"\"\"Calculate the nth Fibonacci number using an efficient iterative approach. ...\"\"\"\n    if n < 0:\n        raise ValueError(\"Input must be a non-negative integer.\")\n    previous, current = 0, 1\n    for _ in range(n):\n        previous, current = current, previous + current\n    return previous"
}
```

```json
{
  "id": "sum_boilerplate",
  "domain": "math",
  "text": "**Question:** What is the sum of integers from 1 to 40?\n...\n**Answer:** The sum of integers from 1 to 40 is **820**."
}
```

This smoke run kept 4 rows (`fib_ok`, `add_simple`, `sum_boilerplate`, `frac_incomplete`).

`quick.yaml` processes up to 3 code docs and 2 math docs. Decontam refs are a HumanEval-style signature and a GSM8K-style sentence.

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

From `swallow_rewrite/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 code docs + 2 math docs → syntax / SGCR / SCOR / math rewrite / decontam)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 Python snippets, 2 math scraps, heuristic style scores, flash rewriter). The paper builds SwallowCode (~16.1B tokens from The-Stack-v2 Python) and SwallowMath (~2.3B tokens from FineMath-4+) with pylint ≥ 7.0 and Llama-3.3-70B-Instruct rewrites. To approximate that **rewrite** path (not continual pretraining), do the following.

### 1. Prepare full code, math, and decontam dumps

Replace `code_docs.jsonl` with Python snippets (`id`, `text`; optional `domain`). Replace `math_docs.jsonl` with FineMath-style problem text. Replace `decontam_refs.jsonl` with HumanEval / GSM8K / MATH items you must not leak. Full Stack / FineMath dumps are not shipped here.

### 2. Raise caps and align filters

Create a new YAML (copy `quick.yaml`) and point the three input paths at the full JSONL.

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| code input | The-Stack-v2 Python | 3 mock snippets, `max_code: 3` |
| math input | FineMath-4+ | 2 mock docs, `max_math: 2` |
| style filter | pylint ≥ 7.0 (+ comment heuristic) | heuristic score; `use_pylint: false`; low scores still rewrite |
| rewriter | Llama-3.3-70B-Instruct | `qwen/qwen3.5-flash-02-23` |
| decontam | benchmark contamination checks | token Jaccard `≥ 0.8` vs two fixture refs |

Raise `max_code` / `max_math` to cover the dump. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full The-Stack-v2 / FineMath-4+ downloads and 16.1B / 2.3B token corpus builds
- Real pylint scoring and the paper’s ten-rule SCOR prompt
- Llama-3.3-70B-Instruct local serving
- 50B-token continual pretraining of Llama-3.1-8B and HumanEval / GSM8K / MATH evals
- Released SwallowCode / SwallowMath dataset hosting

Also known stand-ins vs the paper: flash rewriter; heuristic style score that does not drop low-scoring code; short SGCR / SCOR prompts instead of the full appendix prompts; Jaccard decontam on two fixture refs.
