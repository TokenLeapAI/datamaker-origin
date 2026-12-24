# gem_text2traj

**Paper:** Unlocking Implicit Experience: Synthesizing Tool-Use Trajectories from Text  
**Authors:** Zhihao Xu, Rumei Li, Jiahuan Li, Rongxiang Weng, Jingang Wang, Xunliang Cai, Xiting Wang (Renmin University of China / Meituan)  
**Venue:** ACL 2026  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **GEM** text-to-trajectory path. Given unstructured procedural text, it filters for multi-step workflows, extracts workflows and OpenAI-style tools, generates a multi-turn trajectory, refines it, then applies rule checks and an LLM judge.

Stages:

1. **Load** — `texts.jsonl` (`id`, `text`); snapshot to `loaded.jsonl`.
2. **Text filtering** — prompt `prompts/filter.md`; keep rows whose JSON has `multi_step: true` → `filter_decisions.jsonl`, `filtered.jsonl`.
3. **Workflow and tool extraction** — prompt `prompts/extract.md`; parse `workflows` and `tools` → `extracted.jsonl`.
4. **Trajectory generation** — prompt `prompts/generate.md` conditioned on the source text and extracted JSON → `generated.jsonl`.
5. **Refinement** — prompt `prompts/refine.md`; if parse fails, keep the generated trajectory → `refined.jsonl`.
6. **Validation** — rule check (OpenAI-style tool schema, system-first messages, known tool names, JSON arguments). Failures drop. Survivors go to the judge prompt `prompts/judge.md`; `pass: true` rows are kept in `final.jsonl` with the judge payload attached.

It does **not** sample Ultra-FineWeb / WikiHow at million-segment scale, SFT a Qwen3 trajectory synthesizer, train Qwen3-8B / 32B, or run BFCL / τ²-bench evals.

## Example walkthrough (one kept procedural text)

Real `quick.yaml` smoke run (`run-20261222-094302`). LLM generations can vary across runs.

### 1. Load inputs

```json
{
  "id": "how_order",
  "text": "To place a takeout order: first search the menu for an item, then add the item to the cart, apply any coupon, and finally submit the order. If the item is unavailable, ask the user for a substitute."
}
```

The fixture has three texts: two how-to procedures (`how_order`, `how_ticket`) and a descriptive tea-history paragraph (`essay`).

### 2. Filter → `filtered.jsonl`

`how_order` and `how_ticket` were kept as multi-step. `essay` was dropped (`multi_step: false`).

### 3. Extract → `extracted.jsonl`

For `how_order` the extractor returned two workflows (`Place Takeout Order`, `Handle Unavailable Item`) and five tools, including `search_menu`, `add_to_cart`, `apply_coupon`, `submit_order`, and `request_substitute`.

### 4–5. Generate + refine → `refined.jsonl`

The generated trajectory searched for `Spicy Tuna Roll`, received an unavailable result, and stopped after that tool turn. Refinement expanded the toolset with `validate_coupon` and changed the user opening to a vaguer sushi / discount request that the assistant answers by asking for missing details:

```json
{
  "id": "how_order",
  "system": "You are a takeout ordering assistant. Follow the workflow: search menu, add to cart, apply coupon, submit order. If an item is unavailable, use request_substitute. If the user's request is vague or missing details (like specific items or coupon codes), ask for clarification before proceeding.",
  "messages": [
    {"role": "system", "content": "You are a takeout ordering assistant. ..."},
    {"role": "user", "content": "I want to get some sushi and maybe use a discount code I have."},
    {"role": "assistant", "content": "I'd be happy to help you order sushi! Could you please specify which sushi rolls you're interested in, and what is the exact discount code you'd like to use?"}
  ]
}
```

### 6. Validate → `final.jsonl`

Both refined trajectories passed the rule check. The judge kept `how_order`:

```json
{
  "pass": true,
  "reason": "The assistant's response correctly identifies missing details (specific sushi items and the exact discount code) as per the system instructions. It asks for clarification without hallucinating any tool parameters or capabilities not defined in the provided schema."
}
```

`how_ticket` did not appear in `final.jsonl` on this run. `run_summary.json`: `"loaded": 3`, `"filtered": 2`, `"final": 1`.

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

From `gem_text2traj/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture texts → filter → extract → generate → refine → validate)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 short texts, flash chat filter / extractor / generator / judge). The paper samples ~2.5M Ultra-FineWeb segments, synthesizes 10K–70K trajectories with GLM-4.6, judges with Qwen3-32B, and optionally distills the pipeline into a Qwen3-8B synthesizer. To approximate that **text-to-trajectory** path (not SFT or evals), do the following.

### 1. Prepare procedural text

Replace `texts.jsonl` with unstructured passages (`id`, `text`) from Ultra-FineWeb, WikiHow, or similar how-to corpora. Full dumps are not shipped here.

### 2. Raise generation coverage

Create a new YAML (copy `quick.yaml`) and point `texts` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | Ultra-FineWeb + WikiHow | 3 mock texts |
| filter / annotator | Qwen3-8B | `qwen/qwen3.5-flash-02-23` |
| teacher / generator | GLM-4.6 | same flash chat model |
| judge | Qwen3-32B | same flash chat model |
| trajectory length | ~46 turns / 16.3 tool calls | short fixture dialogues |
| `max_tokens` | long multi-turn JSON | `2048` |

Point `model` at a strong teacher comparable to GLM-4.6, and raise `max_tokens` if refined trajectories truncate.

### 3. Prefer a stronger judge

The paper uses Qwen3-32B for hallucination checks after rule filters (~30% rule drop, ~10% judge drop). Keep `--print-llm-io` off at scale.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full Ultra-FineWeb / WikiHow sampling
- SFT of Qwen3-8B / Qwen3-32B and the trajectory synthesizer
- BFCL V3 Multi-Turn and τ²-bench evals
- APIGEN-MT / Simia-Tau / MUA / TOUCAN baselines

Also known stand-ins vs the paper: one chat model for filter, extract, generate, refine, and judge; tiny fixture texts; rule checks that verify schema and tool names rather than a full OpenAI function-calling executor.
