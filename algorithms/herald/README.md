# herald

**Paper:** Herald: A Natural Language Annotated Lean 4 Dataset  
**Authors:** Guoxiong Gao, Yutong Wang, Jiedong Jiang, Qi Gao, Zihan Qin, Tianyi Xu, Bin Dong  
**arXiv:** [https://arxiv.org/abs/2410.10878](https://arxiv.org/abs/2410.10878)  
**GitHub:** [https://github.com/frenzymath/herald_translator](https://github.com/frenzymath/herald_translator)

## Pipeline description

This project implements a compact **Herald-style** formal-to-informal annotation loop. Given Lean-like statements and dependency ids, it translates in dependency order, paraphrases the informal text, and NLI-checks the paraphrase. Failed paraphrases keep the original informal statement.

Stages:

1. **Load + dependency order** — JSONL rows with `id`, `formal`, optional `deps`. Topological visit so a statement is processed after deps that exist in the file. Write `ordered.jsonl`.
2. **Informalize** — prompt `prompts/informalize.md` with already-translated dependency text (`{deps}`, `{formal}`). Missing deps show as `(pending)` only if a dep id is listed but not yet translated; after topo order, listed deps in the file should already be filled.
3. **Augment** — prompt `prompts/augment.md` paraphrases the informal statement (`{text}`).
4. **NLI check** — prompt `prompts/nli_check.md` (`{a}` informal, `{b}` paraphrase); pass if the reply starts with `y`. Call uses hardcoded `temperature=0.0`, `max_tokens=8`. Write every attempt to `pairs_raw.jsonl`.
5. **Keep** — NLI pass → `kept.jsonl` with the paraphrase. NLI fail → still keep the original informal row (`augmented: null`, `decision: keep_original_only`) and also write the failed attempt to `filtered_aug.jsonl`.
6. **Summary** — `run_summary.json` with `docs`, `kept`, `model`.

It does **not** run Lean-Jixia, Mathlib4 extraction, tactic-state augmentation, Herald Translator training, or miniF2F evals.

## Example walkthrough (one statement)

Below is one real path from `quick.yaml` for fixture `t2`, which depends on `t1`. LLM strings can vary across runs.

### 1. Load inputs (after dependency order)

`t1` is translated first (`deps: []`). Then `t2`:

```json
{
  "id": "t2",
  "formal": "theorem add_assoc (a b c : Nat) : (a + b) + c = a + (b + c)",
  "deps": ["t1"]
}
```

### 2–5. Informalize, augment, NLI → `pairs_raw.jsonl` / `kept.jsonl`

On this smoke run the paraphrase passed NLI:

```json
{
  "id": "t2",
  "formal": "theorem add_assoc (a b c : Nat) : (a + b) + c = a + (b + c)",
  "informal": "For any natural numbers $a$, $b$, and $c$, the sum $(a + b) + c$ is equal to $a + (b + c)$.",
  "augmented": "For all natural numbers $a$, $b$, and $c$, the equality $(a + b) + c = a + (b + c)$ holds.",
  "nli_ok": true,
  "nli_raw": "YES"
}
```

If NLI fails, `kept.jsonl` still stores the original informal text with `"augmented": null` and `"decision": "keep_original_only"`, and the failed attempt is also written to `filtered_aug.jsonl`.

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

From `herald/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 Lean-like theorems → dependency-order informalize → paraphrase + NLI)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 Nat lemmas, flash chat model). The paper informalizes Mathlib4 at library scale and trains a translator. To approximate that **annotation** pipeline (not translator SFT or autoformalization), do the following.

### 1. Prepare formal statements

Replace `documents.jsonl` with extracted theorems (schema: `id`, `formal`, `deps`). The paper uses Lean-Jixia on Mathlib4 (head statements, kind, docstrings, neighbors, dependent theorems). This package only reads `formal` plus `deps`. Mathlib4 is not shipped here.

### 2. Raise annotation knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| statements | Mathlib4 (~291k original; 580k after tactic aug) | 4 mock theorems |
| context | Jixia metadata + dependency NL + RAG neighbor | `deps` informal text only |
| order | dependency level / DAG | DFS topo over `deps` |
| augmentation | tactic-state statements + LLM NL paraphrases | one textbook paraphrase |
| validation | Lean compile + back-translation / NLI | LLM YES/NO on paraphrase vs informal |
| scale | 580k NL-FL statement pairs, 45k proof pairs | 4 kept rows |

Raise `max_tokens` for longer theorems. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer the official Herald stack for paper-faithful translation

For Jixia extraction, the Herald translator, and back-translation checks, use [frenzymath/herald_translator](https://github.com/frenzymath/herald_translator). This package only writes informal / paraphrase pairs.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Lean-Jixia extraction, Mathlib4 dumps, and proof informalization
- Tactic-state statement synthesis and Lean compiler validation
- Herald Translator fine-tuning (NL↔FL) and OpenHermes mix
- miniF2F / textbook / Stacks Project autoformalization evals

Also known stand-ins vs the paper: handwritten `deps` instead of Jixia; paraphrase NLI instead of back-translation; YAML `reasoning` is loaded but not sent on the chat request.
