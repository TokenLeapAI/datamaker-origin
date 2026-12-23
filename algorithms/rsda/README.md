# rsda

**Paper:** RSDA: Restoring Stale Data Affinity via Dynamic Renovation Strategy for Mitigating Data Scarcity  
**Authors:** Yidan Liang, Jia Zhu, Weijie Shi, Hanghui Guo, Yue Cui, Jiawei Shen, Guoqing Ma, Jingjiang Liu, Qingyu Niu, Yilin Wang, Shimin Di, Jiajie Xu (Zhejiang Normal University / Southeast University / HKUST / Alibaba / Soochow University)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/wenfiii/RSDA](https://github.com/wenfiii/RSDA)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **RSDA** stale-instruction renovation path. Given Alpaca-style rows, it asks an LLM for uncertainty plus strategy-alignment scores, computes Potential Entropy, stratifies each sample into renovate / reserve / discard, rewrites renovated components with the paper’s strategy library, and merges renovated rows with reserved originals.

Stages:

1. **Load** — `samples.jsonl` (`id`, `instruction`, `input`, `output`); snapshot to `loaded.jsonl`.
2. **Single-pass evaluation** — prompt `prompts/evaluate.md`; parse JSON `hpred` and alignment scores `ins_1`, `inp_1`, `inp_2`, `out_0`–`out_3`. Failed / unparsed evals are marked `ok: false` with `hpred: 1.0`.
3. **Potential Entropy + stratification** — component presence \(\phi\) is 0 when that field is blank. Strategy gap uses paper weights \(\gamma_{ins}=0.15\), \(\gamma_{inp}=0.35\), \(\gamma_{out}=0.50\). After min-max normalization, \(E_{pot} = \alpha \hat h + \beta \widehat{S}_{gap}\) (`alpha: 0.4`, `beta: 0.6`). Thresholds: \(\tau\) = `tau_percentile` of \(E_{pot}\), \(\tau_1\) = `tau1_percentile`, \(\tau_2\) = median quality \(q\) among rows with \(E_{pot} < \tau_1\). Unparsed evals discard. Renovate when \(\tau_1 \le E_{pot} < \tau\). Reserve when \(E_{pot} < \tau_1\) and \(q \ge \tau_2\). Everything else discards.
4. **Mark-driven renovation** — for up to `max_renovate` renovate-stream rows, set marks from strategy gaps vs `delta_*`. Instruction mark `1` uses `ins_positive`; input mark `1` / `2` uses `inp_story` / `inp_domain`; output always rewrites, defaulting to `out_cot` unless marks `1`–`3` select diverse / dense / semantic. If the input text changed and the input mark is not domain-transfer, run `out_recompute`. Failures go to discard.
5. **Corpus integration** — `final.jsonl` is renovated rows followed by reserved originals.

It does **not** train Llama / Qwen, compute Qwen3 token-level predictive entropy, or run GSM8K / HumanEval / MMLU evals.

## Example walkthrough (one renovated sample, one reserved sample)

Real `quick.yaml` smoke run (`run-20261223-160352`). LLM scores and rewrites can vary across runs.

### 1. Load inputs

```json
{
  "id": "alpaca_04",
  "instruction": "Give a short answer.",
  "input": "Tom has 3 boxes with 4 pencils each. He gives away 5 pencils. How many remain?",
  "output": "7"
}
```

The fixture has five rows: two reasonable math items (`alpaca_01`, `alpaca_02`, `alpaca_04`), a nearly empty rewrite stub (`alpaca_03`), and a nonsense row (`alpaca_05`).

### 2. Evaluation → `eval_scores.jsonl`

```json
{
  "id": "alpaca_04",
  "ok": true,
  "hpred": 0.15,
  "scores": {
    "ins_1": 0.95,
    "inp_1": 0.2,
    "inp_2": 0.0,
    "out_0": 0.0,
    "out_1": 0.0,
    "out_2": 0.8,
    "out_3": 0.0
  }
}
```

On this run `alpaca_02` scored `hpred: 0.05` with stronger output-strategy alignment; `alpaca_05` scored high uncertainty and near-zero alignments.

### 3. Potential Entropy → `stratify.jsonl`

This run’s thresholds: `tau ≈ 0.861`, `tau1 ≈ 0.0444`, `tau2 = 1.3`.

```json
{
  "id": "alpaca_04",
  "instruction": "Give a short answer.",
  "input": "Tom has 3 boxes with 4 pencils each. He gives away 5 pencils. How many remain?",
  "output": "7",
  "stream": "renovate",
  "epot": 0.04444444444444445,
  "q": 1.95,
  "sgap": 0.38749999999999996,
  "hpred": 0.15
}
```

`alpaca_02` reserved (`epot ≈ 0.0441 < tau1`, `q = 1.3`). `alpaca_05` discarded (`epot ≈ 0.987 ≥ tau`). `alpaca_01` and `alpaca_03` also renovated. Counts: renovate 3, reserve 1, discard 1.

### 4. Marks + rewrite → `renovated.jsonl`

`alpaca_04` marks: `ins: 0` (instruction already aligned), `inp: 2` (domain transfer), `out: 1` (multiple solution paths):

```json
{
  "id": "alpaca_04",
  "instruction": "Give a short answer.",
  "input": "A library has 3 shelves with 4 books each. They donate 5 books to a school. How many books remain?",
  "output": "This question can be answered using two different approaches, the key difference being whether you calculate the total first or set up a single expression. Method 1: First, find the total number of books by multiplying the number of shelves by the books per shelf (3 × 4 = 12). Then, subtract the donated books from the total (12 - 5 = 7). Method 2: Set up a single arithmetic expression representing the scenario directly: (3 × 4) - 5. Solving this gives 12 - 5, which equals 7. Both methods confirm that 7 books remain.",
  "stream": "renovate",
  "mark": {"ins": 0, "inp": 2, "out": 1},
  "epot": 0.04444444444444445
}
```

### 5. Merge → `final.jsonl`

`final.jsonl` contains the three renovated rows, then reserved `alpaca_02` unchanged. `run_summary.json`: `"final": 4`.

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

From `rsda/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 stale instruction fixtures → eval → stratify → renovate → merge)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock Alpaca-style rows, flash chat evaluator / renovator, `max_renovate: 5`). The paper renovates stale Alpaca-52k / Dolly-15k subsets (final corpora on the order of ~800 samples) with GPT-4o rewrites and a local Qwen3-0.6B entropy model. To approximate that **data-renovation** path (not SFT or evals), do the following.

### 1. Prepare a stale instruction dump

Replace `samples.jsonl` with Alpaca-style rows (schema: `id`, `instruction`, `input`, `output`). Full Alpaca-52k / Dolly-15k dumps are not shipped here.

### 2. Raise renovation coverage

Create a new YAML (copy `quick.yaml`) and point `samples` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seed data | Alpaca-52k / Dolly-15k (stale SFT) | 5 mock rows |
| evaluator | Qwen3-0.6B token entropy + GPT-4o strategy scores | chat JSON `hpred` + alignments |
| renovator | GPT-4o | `qwen/qwen3.5-flash-02-23` |
| \(\alpha,\beta,\gamma\) | 0.4 / 0.6 and 0.15 / 0.35 / 0.50 | same |
| \(\tau, \tau_1\) | 90th / 20th percentile of \(E_{pot}\) | same |
| \(\delta_{ins/out}\), \(\delta_{inp}\) | 0.10 / 0.12 | same |
| renovation cap | full renovate stream | `max_renovate: 5` |

Raise `max_renovate` to cover every renovate-stream row. Point `model` at a strong rewriter comparable to GPT-4o.

### 3. Prefer the paper’s evaluator

The paper’s \(H_{pred}\) is token-level predictive entropy from a small local LM, not a chat model’s self-reported uncertainty. Official code is at [wenfiii/RSDA](https://github.com/wenfiii/RSDA).

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Local Qwen3-0.6B token-probability entropy
- QLoRA SFT of Llama-3-8B / Qwen2.5-7B / Qwen2.5-32B-Instruct
- GSM8K, HumanEval, MBPP, HellaSwag, MMLU, ARC, MATH, IFEval
- AlpaGasus / LIMA / Deita / WizardLM / Magpie baselines

Also known stand-ins vs the paper: chat JSON `hpred` instead of token entropy; `reasoning: none` is forwarded as OpenRouter `reasoning.effort`; empty `input` still counts as a present field only when the stripped string is non-empty (`alpaca_03` has \(\phi_{inp}=0\)).
