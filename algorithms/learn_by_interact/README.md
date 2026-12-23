# learn_by_interact

**Paper:** Learn-by-interact: A Data-Centric Framework for Self-Adaptive Agents in Realistic Environments  
**Authors:** Hongjin Su, Ruoxi Sun, Jinsung Yoon, Pengcheng Yin, Tao Yu, Sercan Ö. Arık  
**arXiv:** [https://arxiv.org/abs/2501.10893](https://arxiv.org/abs/2501.10893)  
**GitHub:** none (no official synthesis repo found; this project is built from the paper)

## Pipeline description

This project implements a **Learn-by-interact** stand-in for environment-specific agent data synthesis. Given documentation snippets, it self-instructs tasks, simulates short textual trajectories, rewrites instructions from those trajectories (backward construction), and keeps pairs that pass a single-model committee YES/NO check.

Stages:

1. **Load inputs** — documentation rows (`id`, `text`) from `documents.jsonl`; snapshot to `loaded.jsonl`.
2. **Self-instruct** — LLM proposes up to `instructions_per_doc` tasks per doc (`prompts/instruct.md`). Lines are stripped of numbering; empty lines are dropped.
3. **Trajectory simulation** — LLM writes a short JSON trajectory (`steps` with `thought` / `action` / `observation`) for each seed task (`prompts/trajectory.md`). Consecutive duplicate `(action, observation)` steps are removed.
4. **Backward construction** — for the full deduped trajectory, and for the last 2 steps when the trajectory has length ≥ 2, the LLM writes a new instruction that the sub-trajectory accomplishes (`prompts/backward.md`).
5. **Committee filter** — the same model judges whether the rewritten instruction aligns with the sub-trajectory (`prompts/committee.md`). Verdicts starting with `y` (case-insensitive) are kept.

It does **not** run real environment rollouts (SWE-bench, WebArena, OSWorld, Spider2-V), multi-model committees, agentic ICL retrieval, or model training / LoRA evals.

## Example walkthrough (one documentation snippet)

Below is one real path from `quick.yaml` for `doc1`. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "doc1",
  "text": "FileManager API: list_files(dir), read_file(path), write_file(path, content), mkdir(path). Working directory starts at /workspace."
}
```

### 2. Self-instruct

The model is asked for `instructions_per_doc` tasks (`2` in `quick.yaml`). On this smoke run the first `doc1` task was:

```text
List all files in the /workspace directory
```

### 3–5. Trajectory, backward construction, committee → `pairs_raw.jsonl` / `kept.jsonl` / `filtered.jsonl`

Each sub-trajectory becomes one row (`id` is `p0`, `p1`, …). This run kept `p0`:

```json
{
  "id": "p0",
  "doc_id": "doc1",
  "seed_task": "List all files in the /workspace directory",
  "instruction": "List all files in the /workspace directory.",
  "trajectory": [
    {
      "thought": "The task is to list all files in the /workspace directory. I need to use the FileManager API's list_files function with the current working directory.",
      "action": "list_files(dir='/workspace')",
      "observation": ["document1.txt", "image.png", "notes.md"]
    }
  ],
  "committee_ok": true
}
```

Rows with `committee_ok: true` are also appended to `kept.jsonl`; others go to `filtered.jsonl`. This run kept 2 pairs and filtered 4. If no pair is kept, the run exits with code 1.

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

From `learn_by_interact/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture docs → 2 instructions each → simulated trajectories + committee)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

There is no resume path: a new timestamped run directory is created each time.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short API/tool docs, `instructions_per_doc: 2`, flash chat model, LLM-simulated trajectories). The paper synthesizes environment-specific agent data from real documentation and live environments. To approximate that **data-generation** pipeline (not ICL retrieval, training, or evals), do the following.

### 1. Prepare full documentation corpora

Replace `documents.jsonl` with environment docs/tutorials (schema: `id`, `text`) for the target agent setting.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | crawled env docs / tutorials | 2 mock API snippets |
| instructions per doc | 3 | `instructions_per_doc: 2` |
| trajectories | live environment rollouts | LLM-simulated JSON, 3 steps max in the prompt |
| backward construction | all sub-trajectories | full traj + last-2-step subtraj |
| committee | Gemini-1.5-pro and Claude-3.5-sonnet must agree | one model, YES/NO |
| generator | Claude-3.5-sonnet | `qwen/qwen3.5-flash-02-23` |
| `max_tokens` | long real trajectories | `512` (instruct call hard-coded to 128) |

Raise `instructions_per_doc` and `max_tokens`; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Real environment interaction (SWE-bench, WebArena, OSWorld, Spider2-V)
- Multi-LLM committee (keep only if all judges agree)
- Agentic ICL retrieval (model-based and observation-based)
- LoRA training of CodeGemma / Codestral and benchmark evals
- Paper-scale document crawling statistics

Also known stand-ins vs the paper: flash chat model + tiny instruction counts; simulated textual trajectories instead of environment steps; a single YES/NO judge instead of a two-model committee.
