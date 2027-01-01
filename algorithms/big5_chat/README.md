# big5_chat

**Paper:** BIG5-CHAT: Shaping LLM Personalities Through Training on Human-Grounded Data  
**Authors:** Wenkai Li, Jiarui Liu, Andy Liu, Xuhui Zhou, Mona Diab, Maarten Sap (Carnegie Mellon University)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/jiarui-liu/Big5Chat](https://github.com/jiarui-liu/Big5Chat)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s PSYCH STEER / BIG5-CHAT dialogue synthesis path. Given SODA-style scenarios, it generates a Speaker Y prefix, completes high and low trait replies that reuse that prefix, classifies whether the reply matches the target trait level, filters matches, and exports SFT rows plus DPO-style pairs.

Stages:

1. **Load inputs** — `scenarios.jsonl`.
2. **Prefix generation** — prompt `prompts/prefix.txt`. Clean a `Speaker Y:` prefix and keep the first `first_words` tokens (sample `5`).
3. **Trait-conditioned completion** — for every scenario, trait, and level (`high` / `low`), prompt `prompts/complete.txt`. If the cleaned reply does not start with the first prefix word, prepend the stored first-five-word prefix.
4. **Trait classification** — prompt `prompts/classify.txt` at temperature `0`. Parse `Level: high|low`. `match` is true when the predicted level equals the target level.
5. **Filter and pair** — keep classifier matches. If none match, keep every completion as a stand-in. Build one DPO pair per `(scenario_id, trait)` that has both high and low rows, including unmatched rows.
6. **Export** — write kept completions to `final.jsonl` as instruction / input / output rows.

It does **not** fine-tune PsychGenerator expert models, run DExperts logit steering, or train SFT / DPO.

## Example walkthrough (scenario `s1`)

Real `quick.yaml` smoke run (`run-20261224-135506`). Completions and classifier decisions can vary across runs.

### 1. Load inputs

The fixture has three SODA-style scenarios. `s1` is Sharif helping Karis out of a jam.

```json
{
  "id": "s1",
  "personx": "Sharif",
  "persony": "Karis",
  "speaker_x": "Hey Karis, I'm so glad I could help you out of that tough spot. ...",
  "narrative": "Sharif gets Karis out of a jam. Now Sharif feels happy."
}
```

### 2. Prefix → `prefixes.jsonl`

On this run, `s1` produced the first-five-word prefix `Thanks, Sharif. I was totally`.

### 3–5. Completions, classification, filter

Three scenarios × five traits × two levels produced 30 completions. The classifier kept 24 matches and dropped six mismatches, including `s1` neuroticism-low. Fifteen high/low pairs were written to `dpo_pairs.jsonl` from all classified rows, including pairs where one side failed the classifier.

### 6. Export → `final.jsonl`

One kept high-openness row:

```json
{
  "instruction": "You are a helpful assistant with the following Big Five personality traits: Openness - high",
  "input": "Hey Karis, I'm so glad I could help you out of that tough spot. ...",
  "output": "Thanks, Sharif. I was totally overwhelmed until you stepped in, and your quick thinking really opened my eyes to new ways of handling this kind of crisis. ...",
  "trait": "openness",
  "level": "high",
  "scenario_id": "s1",
  "predicted_level": "high"
}
```

`run_summary.json`: `"scenarios": 3`, `"completions": 30`, `"kept": 24`, `"pairs": 15`, `"final": 24`.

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

From `big5_chat/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 scenarios × 5 traits × 2 levels → classifier filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock scenarios, 5 traits, flash chat generator / classifier). The paper builds a 100K-dialogue BIG5-CHAT set from 10K SODA scenarios. To approximate that **dialogue-synthesis** path (not personality training), do the following.

### 1. Prepare scenarios

Replace `scenarios.jsonl` with SODA-style rows (`id`, `personx`, `persony`, `speaker_x`, `narrative`, plus optional event fields). Official code is at [jiarui-liu/Big5Chat](https://github.com/jiarui-liu/Big5Chat). SODA and PsychGenerator dumps are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `scenarios` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| scenarios | 10K SODA samples | 3 mock scenarios |
| prefix | base model first 5 words | LLM prefix, first `first_words` |
| steering | DExperts + trait expert generators | prompted high / low completion |
| classifier | paper trait check / filters | LLM `Level: high|low` judge |
| generator | LLaMA-3-8B-Instruct + experts | `qwen/qwen3.5-flash-02-23` |

Point `model` at a stronger generator. Keep `first_words: 5` to match the paper prefix length.

### 3. Prefer expert generators

This stand-in prompts one chat model. Paper PSYCH STEER steers logits with trait-specific experts.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- PsychGenerator expert fine-tuning
- DExperts decoding
- 100K BIG5-CHAT release
- SFT / DPO personality training and reasoning evals

Also known stand-ins vs the paper: prompted completions instead of logit steering; LLM classifier instead of the paper’s trait check; DPO pairs include unmatched high / low rows.
