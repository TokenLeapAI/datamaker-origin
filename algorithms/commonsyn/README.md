# commonsyn

**Paper:** Synthetic Data Generation for Training Diversified Commonsense Reasoning Models  
**Authors:** Tianhui Zhang, Bei Peng, Danushka Bollegala (University of Liverpool / University of Sheffield / Amazon)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/LivNLP/CommonSyn](https://github.com/LivNLP/CommonSyn)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **CommonSyn** path. Given CommonGen-style concept seeds, it expands each seed from two anchors, generates candidate sentences with three strategies, drops sentences that miss keywords or exceed the length cap, scores quality, then keeps locally diverse sentences and a globally ranked subset.

Stages:

1. **Load** — `seeds.jsonl` and `fewshot.jsonl`; snapshot to `loaded_seeds.jsonl` and `loaded_fewshot.jsonl`.
2. **2-seed expansion** — sample two anchors per seed (`random_seed`), then prompt `prompts/expand.md` with `NUM_TO_ADD`. Parse added keywords. If expansion fails, keep the anchors only → `concept_sets.jsonl`.
3. **Three-strategy generation** — for each concept set, emit `n_candidates` sentences with dynamic few-shot (`prompts/fewshot.md`, one sentence per call, resampled exemplars), multi-sentence few-shot (one call asking for `N` sentences), and CoT (`prompts/cot.md`, one sentence per call) → `candidates_all.jsonl`.
4. **Coverage + length filter** — keep a sentence only if it covers every concept (inflections allowed) and has at most `max_words` tokens → `coverage_kept.jsonl`.
5. **Quality scoring** — prompt `prompts/quality.md` at temperature `0.0`. Keep scores **≥** `quality_threshold` → `quality_kept.jsonl`.
6. **Local diversity** — per concept set, rank by `1 − mean token-cosine` vs the other survivors and keep the top `local_k` → `local_selected.jsonl`.
7. **Global selection** — min-max normalize quality and global diversity, rank by `quality_norm + diversity_norm`, keep the top `final_k` → `final.jsonl`.

It does **not** train GCR models, download CommonGen / CommonSyn dumps, or evaluate CSQA / PIQA.

## Example walkthrough (one bicycle concept set)

Real `quick.yaml` smoke run (`run-20261222-215053`). Expansion, generations, and scores can vary across runs.

### 1. Load inputs

```json
{"id": "seed-1", "concepts": ["bicycle", "ride", "street"], "references": ["A man rides a bicycle down the street."]}
```

The fixture has three seeds (`seed-1`–`seed-3`) and three few-shot exemplars.

### 2. Expansion → `concept_sets.jsonl`

```json
{"id": "seed-1-exp", "seed_id": "seed-1", "anchors": ["ride", "bicycle"], "added": ["helmet"], "concepts": ["ride", "bicycle", "helmet"]}
```

`seed-2` added `ball`. `seed-3` added `chop`. All three expansions succeeded.

### 3–5. Generate, filter, score

`n_candidates: 2` and three strategies produced 18 candidates. All 18 covered their keywords and scored at least `quality_threshold: 4`. For `seed-1-exp`, CoT produced:

```json
{"id": "seed-1-exp-cot-1", "strategy": "cot", "sentence": "Wearing a helmet is a standard safety practice for anyone who decides to ride a bicycle.", "quality": 9}
```

### 6–7. Local + global selection → `final.jsonl`

`local_k: 2` kept 6 sentences. `final_k: 4` kept:

- `seed-1-exp-cot-1` — helmet / ride / bicycle, quality 9
- `seed-3-exp-dyn-0` — chef / onion / chop, quality 9
- `seed-1-exp-cot-0` — helmet / ride / bicycle, quality 6
- `seed-2-exp-dyn-1` — catch / dog / ball, quality 8

```json
{
  "id": "seed-1-exp-cot-1",
  "prompt": "ride, bicycle, helmet",
  "completion": "Wearing a helmet is a standard safety practice for anyone who decides to ride a bicycle.",
  "quality": 9,
  "diversity": 0.8881056875555264,
  "score": 1.8963934532102582,
  "strategy": "cot"
}
```

`run_summary.json`: `"seeds": 3`, `"candidates": 18`, `"coverage_kept": 18`, `"quality_kept": 18`, `"local_selected": 6`, `"final": 4`.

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

From `commonsyn/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 seeds → expand → 3 strategies → quality / diversity selection)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock seeds, `num_to_add: 1`, `n_candidates: 2`, flash chat generator / scorer, token-cosine diversity). The paper expands CommonGen training seeds with Qwen2.5-72B-Instruct, generates `N=4` candidates per strategy, scores with Gemini-2.5-flash, and selects with SimCSE embeddings. To approximate that **data-generation** path (not SFT or evals), do the following.

### 1. Prepare CommonGen-style seeds

Replace `seeds.jsonl` with concept-set rows (`id`, `concepts`, optional `references`). Replace `fewshot.jsonl` with human-written exemplars. Full CommonGen / CommonSyn dumps are not shipped here. Official dataset and pipeline code are at [LivNLP/CommonSyn](https://github.com/LivNLP/CommonSyn).

### 2. Raise generation and selection knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | CommonGen training concept sets | 3 mock seeds |
| generator | Qwen2.5-72B-Instruct, T=1.0 | `qwen/qwen3.5-flash-02-23` |
| `num_to_add` | 1–3 bridge concepts | `1` |
| `n_candidates` | 4 per strategy | `2` |
| `fewshot_k` | 5 | `2` |
| quality scorer | Gemini-2.5-flash, drop `< 4` | flash chat, `quality_threshold: 4` |
| diversity | SimCSE embeddings | token cosine |
| `max_words` | 22 | `22` |

Raise `n_candidates`, `fewshot_k`, `local_k`, and `final_k`. Point `model` at a strong generator.

### 3. Prefer SimCSE for diversity

This stand-in uses token-count cosine. Paper local / global diversity uses SimCSE sentence embeddings.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full CommonGen / CommonSyn construction at paper scale
- GCR SFT on CommonSyn
- Quality metrics (Win-Tie Rate, Coverage) and diversity metrics (Self-CosSim, Vendi)
- CSQA / PIQA catastrophic-forgetting checks

Also known stand-ins vs the paper: flash chat for expansion, generation, and scoring; token cosine instead of SimCSE; three fixture seeds instead of the CommonGen training pool.
