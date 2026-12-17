# LLM-CARe (`llm_care`)

Minimal quick-run of Critic–Adviser–Reviser cyclic refinement for synthetic EMR corpus generation from
[Critic–Adviser–Reviser Cyclic Refinement: Towards High-Quality EMR Corpus Generation with LLMs](https://openreview.net/forum?id=7y11BdJIOp)
(Ning et al., ICLR 2026), based on [THUMLP/LLM-CARe](https://github.com/THUMLP/LLM-CARe).

From a condition id + tiny reference targets, this project:

1. Generates draft EMR JSON fields
2. Applies a corpus-level demographic typicality nudge (sex/age vs ref)
3. Runs section-level Critic → Adviser → Reviser on completeness criteria
4. Emits refined EMR records

It does **not** run local vLLM, full entity-coverage corpus planning, or 32B judges.


## Supported tasks

- Stage-wise cyclic refinement of synthetic electronic medical records

## Prerequisites

- Python 3.10+
- OpenRouter API key via `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)`

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

| Key | Paper / upstream | Quick |
|-----|------------------|-------|
| drafts | large Chinese EMR set | `n_drafts: 2` |
| criteria | full completeness/consistency/correctness suites | `max_criteria: 3` |
| refine rounds | multi | `max_refine_rounds: 1` |
| corpus critic | full distribution + entities | sex/age allocator stand-in |
| model | vLLM chat model | `qwen/qwen3.5-flash-02-23` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `conditions.json`, `ref_targets.json`, `criteria.json`.

**Output:** `run-<timestamp>/` with `drafts.jsonl`, `critiques.jsonl`, `kept.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Per-draft refine failures are logged; drafts may still be kept.
- Exit code 1 if no drafts remain.
