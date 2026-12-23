# instruction_backtranslation

**Paper:** Self-Alignment with Instruction Backtranslation  
**Authors:** Xian Li, Ping Yu, Chunting Zhou, Timo Schick, Omer Levy, Luke Zettlemoyer, Jason Weston, Mike Lewis (Meta)  
**arXiv:** [https://arxiv.org/abs/2308.06259](https://arxiv.org/abs/2308.06259)  
**GitHub:** none (this project is built from the paper; seed / ClueWeb dumps are not shipped)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **instruction backtranslation** self-augmentation path. Given a small seed of instruction–output pairs and an unlabeled text corpus, it drops short segments, asks an LLM to invent an instruction for each remaining segment, scores the candidate pair 1–5, and keeps seeds plus candidates whose score is at least `min_score`.

Stages:

1. **Load** — `seeds.jsonl` (`id`, `instruction`, `output`) and `corpus.jsonl` (`id`, `text`); snapshot seeds to `seeds.jsonl` in the run dir.
2. **Length filter** — drop corpus rows with fewer than `min_words` whitespace tokens (`reason: short` in `filtered.jsonl`).
3. **Backtranslate** — prompt `prompts/backtranslate.md` (`{text}`); the reply (stripped) becomes the candidate instruction. Hard-coded generation cap: `max_tokens=64`.
4. **Score** — prompt `prompts/score.md` (`{instruction}`, `{text}`); parse `SCORE: <n>` (case-insensitive). Unparsed replies become `0`. Scoring uses `temperature=0.0` and `max_tokens=8`.
5. **Curate** — copy each seed into `kept.jsonl` with `score: 5`, `source: seed`. Keep a candidate when `score >= min_score` (`source: backtranslation`); otherwise write `reason: low_score`.

It does **not** train a LLaMA backward model, segment ClueWeb, iterate Humpback self-training, or run AlpacaEval / human preference evals.

## Example walkthrough (one kept candidate)

Real `quick.yaml` smoke run (`run-20261223-160716`). LLM instructions and scores can vary across runs.

### 1. Load inputs

Seed:

```json
{
  "id": "s1",
  "instruction": "Explain photosynthesis briefly.",
  "output": "Photosynthesis converts light into chemical energy in plants."
}
```

Corpus row `u1`:

```json
{
  "id": "u1",
  "text": "The mitochondria is often called the powerhouse of the cell because it produces ATP through cellular respiration."
}
```

The fixture also has spam line `u2` and a Python-sorting paragraph `u3`.

### 2. Length filter → `filtered.jsonl`

`u2` has 5 words, below `min_words: 15`:

```json
{
  "id": "u2",
  "text": "Buy now click spam !!!",
  "reason": "short"
}
```

`u1` (17 words) and `u3` (24 words) continue. `segments: 2`.

### 3–4. Backtranslate + score → `candidates.jsonl`

```json
{
  "id": "u1",
  "instruction": "Explain why mitochondria are often referred to as the powerhouse of the cell.",
  "output": "The mitochondria is often called the powerhouse of the cell because it produces ATP through cellular respiration.",
  "score": 4.0,
  "source": "backtranslation"
}
```

`u3` was scored `4.0` with instruction `Explain how to sort a list in Python.`

### 5. Curate → `kept.jsonl`

Seeds are always kept (`score: 5`). Both candidates cleared `min_score: 4`:

```json
{
  "id": "s1",
  "instruction": "Explain photosynthesis briefly.",
  "output": "Photosynthesis converts light into chemical energy in plants.",
  "score": 5,
  "source": "seed"
}
```

```json
{
  "id": "u1",
  "instruction": "Explain why mitochondria are often referred to as the powerhouse of the cell.",
  "output": "The mitochondria is often called the powerhouse of the cell because it produces ATP through cellular respiration.",
  "score": 4.0,
  "source": "backtranslation"
}
```

`run_summary.json`: `"seeds": 1`, `"segments": 2`, `"kept": 3`.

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

From `instruction_backtranslation/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (1 seed + 3 corpus lines → length filter → backtranslate + score → keep)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (1 seed pair, 3 corpus lines, chat-model prompt stand-in for a trained backward model). The paper starts from 3,200 Open Assistant seeds and ~502K ClueWeb segments, then self-curates with the intermediate instruction model. To approximate that **data-generation** path (not Humpback training or evals), do the following.

### 1. Prepare seeds and an unlabeled corpus

Replace `seeds.jsonl` with human instruction–output pairs (`id`, `instruction`, `output`). Replace `corpus.jsonl` with self-contained human-written segments (`id`, `text`). Open Assistant seeds and ClueWeb are not shipped here.

### 2. Raise corpus size and curation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | 3,200 Open Assistant pairs | 1 mock pair |
| unlabeled corpus | ~502K ClueWeb segments | 3 mock lines |
| backward model | LLaMA fine-tuned on seeds to predict \(p(x \mid y)\) | chat prompt `backtranslate.md` |
| curator | intermediate instruction model, 5-point scale | same chat model, `SCORE:` prompt |
| keep threshold | score ≥ 4 or ≥ 4.5 | `min_score: 4` |
| segment filter | 600–3000 chars, n-gram Jaccard dedup, header heuristics | `min_words: 15` only |
| generator | LLaMA 7B / 33B / 65B / 70B | `qwen/qwen3.5-flash-02-23` |

The runner hard-codes backtranslation to `max_tokens=64` and scoring to `max_tokens=8`. Raise those caps in `run.py` if replies truncate. Prefer a model that emits only the instruction / `SCORE:` line.

### 3. Prefer a trained backward model

The paper’s quality comes from fine-tuning LLaMA as \(M_{yx}\) on seeds, then using a stronger instruction model as the curator. This package uses one chat endpoint for both roles.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training the backward model \(M_{yx}\) and the Humpback instruction models
- ClueWeb preprocessing (length, dedup, header quality)
- Two-iteration self-curation after each fine-tune
- System-prompt tagging of seed vs web-augmented rows
- AlpacaEval, human preference, and reasoning / MMLU evals

Also known stand-ins vs the paper: a single chat model for both generation and scoring; YAML `max_tokens` / `reasoning` are loaded but generation caps are hard-coded and `reasoning` is not sent on the chat request; length filter counts whitespace words rather than characters.
