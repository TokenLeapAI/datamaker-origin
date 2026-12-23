# extractor_instruct

**Paper:** AirQA: A Comprehensive QA Dataset for AI Research with Instance-Level Evaluation  
**Authors:** Tiancheng Huang, Ruisheng Cao, Yuxin Zhang, Zhangyi Kang, Zijian Wang, Chenrun Wang, Yijie Luo, Hang Zheng, Lirong Qian, Lu Chen, Kai Yu (Shanghai Jiao Tong University)  
**arXiv:** [https://arxiv.org/abs/2509.16952](https://arxiv.org/abs/2509.16952)  
**GitHub:** [https://github.com/OpenDFM/AirQA](https://github.com/OpenDFM/AirQA) (Explorer / Tracker / prompts / eval catalog; Actor reconstructed from paper Sec. 3.4 + App. B)

## Pipeline description

This project implements the paper’s **ExTrActor** instruction-data synthesis recipe for AI-paper QA agents. Given a mock paper corpus (metadata + MinerU-style sections / tables / formulas / chunks) and AirQA’s 19-function evaluator catalog, it synthesizes AirQA-style examples, collects ReAct tool-use trajectories against a mock vectorstore + metadata DB, filters invalid-ending windows, and emits sliding-window ShareGPT JSONL.

Stages:

1. **Load inputs** — papers (`uuid`, `title`, `abstract`, `conference`, `year`, `sections` / `tables` / `formulas` / `chunks`) and `evaluations.json`.
2. **Explorer** — LLM synthesizes natural-language QA (single text/table/formula; retrieval; comprehensive / multiple supported).
3. **Tracker** — chooses evaluators, answer formats, and tags (LLM for single/comprehensive; fixed for retrieval; rule merge for multiple).
4. **Actor** — ReAct tool-use trajectories (`Retrieve` / `Query` / `Answer`) against the mock env.
5. **Filter + sliding window** — drop windows ending on invalid actions; pack size-`window_size` ShareGPT conversations.

It does **not** download arXiv PDFs, run MinerU, host Milvus/DuckDB, or fine-tune models. A separate grading CLI (`eval_run.py`) ports AirQA’s 19 instance-level evaluators for scoring predictions against gold examples (not part of the synthesis pipeline).

## Example walkthrough (one source paper)

Below is one real path from `quick.yaml` for paper `paper-selfinstruct-003`, through Explorer → Tracker → Actor → ShareGPT (first example of a 2-example run). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

Table used by Explorer (`single_table`):

```json
{
  "uuid": "paper-selfinstruct-003",
  "title": "Self-Instruct: Aligning Language Models with Self-Generated Instructions",
  "conference": "ACL",
  "year": 2023,
  "tables": [
    {
      "caption": "Table 3: Instruction counts.",
      "html": "<table><tr><th>Stage</th><th>Count</th></tr><tr><td>Generated</td><td>82000</td></tr><tr><td>After filter</td><td>52000</td></tr></table>"
    }
  ]
}
```

### 2. Explorer + Tracker → `examples.jsonl`

```json
{
  "uuid": "70cdd485-f97b-4bc1-8365-b219566138f9",
  "question": "What is the difference in instruction count between the Generated stage and the After filter stage?",
  "answer_format": "Your answer should be a single integer representing the calculated difference.",
  "tags": ["single", "table", "objective"],
  "anchor_pdf": ["paper-selfinstruct-003"],
  "reference_pdf": [],
  "conference": [],
  "evaluator": {
    "eval_func": "eval_int_exact_match",
    "eval_kwargs": {"gold": 30000}
  },
  "annotator": "qwen/qwen3.5-flash-02-23",
  "context": "Table 3: Instruction counts.\n<table>...",
  "answer": "30000"
}
```

### 3. Actor trajectory (ReAct)

First turn (Retrieve):

```text
Thought: I need to find the instruction counts for the "Generated stage" and the "After filter stage" mentioned in the paper with ID 'paper-selfinstruct-003'. ...
Action: Retrieve(query="paper-selfinstruct-003 Generated stage After filter stage instruction count", limit=5)
```

Final turn (Answer) after several Retrieve / parse-error corrections:

```text
Thought: ... confirms the numbers: "We generate 52,000 instructions after filtering from an initial pool of approximately 80,000 generated instructions."
- Generated stage count: 80,000
- After filter stage count: 52,000
The difference is 80,000 - 52,000 = 28,000.
Action: Answer(answer=28000)
```

(Note: the gold table says 82000−52000=30000; the Actor’s mock-chunk retrieval can disagree with the Explorer table context—this is expected on the tiny fixture.)

### 4. Filter + sliding window → `sharegpt_instructions.jsonl`

Windows of size 5 over the trajectory; windows ending on an invalid action are dropped. Example first window (`window_index: 0`):

```json
{
  "id": "70cdd485-f97b-4bc1-8365-b219566138f9-w0",
  "example_uuid": "70cdd485-f97b-4bc1-8365-b219566138f9",
  "conversations": [
    {"from": "human", "value": "You are an agent answering questions about AI research papers..."},
    {"from": "gpt", "value": "Thought: ...\nAction: Retrieve(query=\"paper-selfinstruct-003 Generated stage After filter stage instruction count\", limit=5)"}
  ],
  "window_index": 0,
  "ended_valid": true
}
```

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

From `extractor_instruct/`, pick a sample config. Each synthesis run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 mock papers → 2 examples)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, ...)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `examples.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

### Grade (separate)

```bash
python3 eval_run.py --config io_data/config/eval_quick.yaml
python3 eval_run.py --config io_data/config/eval_quick.yaml --self-grade
python3 eval_run.py --config io_data/config/eval_quick.yaml --enable-llm --print-llm-io
```

Quick config defaults to **objective-only** (no LLM judge calls). `--enable-llm` turns on the 6 LLM-based evaluators. `--self-grade` scores each gold `answer` against itself.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock papers, `n_examples: 2`, `max_turns: 4`). The paper’s ExTrActor synthesis scales to ~**10k arXiv papers** and ~**4k trajectories** with Qwen2.5-32B-Instruct. To approximate that **data-generation** pipeline (not SFT / AirQA leaderboard eval), do the following.

### 1. Prepare a full paper corpus

Convert each paper to the seed JSONL schema (`uuid`, `title`, `abstract`, `conference`, `year`, plus `sections` / `tables` / `formulas` / `chunks`). Paper-scale extraction uses **MinerU** (+ PDF / image modalities). This repo only ships 3 fixtures under `io_data/input_data/`; full corpora and PDFs are not included.

### 2. Raise synthesis budgets

Create a new YAML (copy `quick.yaml`) and point `papers` / outputs at the full paths. Paper settings vs sample defaults:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| papers / synthesis pool | ~10,000 | 3 fixtures |
| `n_examples` / trajectories | ~4,000 | `2` |
| Explorer / Tracker / Actor model | Qwen2.5-32B-Instruct | `qwen/qwen3.5-flash-02-23` |
| `max_turns` | 20 | `4` |
| `window_size` | 5 | already `5` |
| `explore_attempts` | ~5–10 | `2` |
| `temperature` | `0.7` | already `0.7` |
| image explore | yes | skipped |
| `workers` | batched / API | raise above `1` if you parallelize |

Increase `n_examples` and enable `modes` covering `single` / `retrieval` / `comprehensive` / `multiple` until you have enough ShareGPT windows for training.

### 3. Prefer real retrieval backends (optional fidelity)

Paper Actor tools talk to **Milvus** (vectorstore) and **DuckDB** (metadata). This repo uses keyword chunk search + a tiny SQL-ish metadata table over fixtures. For a closer match, replace `lib/env.py` with production Retrieve / Query backends while keeping the same App. B action schemas.

### 4. Use paper-scale generators

Point `model` at a strong OpenAI-compatible endpoint (local vLLM or OpenRouter) with Qwen2.5-32B-class capacity. Raise concurrency if you extend the serial pipeline.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- arXiv PDF crawl / MinerU / pdf2image image exploration
- Full AirQA human annotation pipeline
- LLaMA-Factory / LoRA SFT on ShareGPT trajectories
- AirQA benchmark evaluation tables / leaderboard
- Production Milvus / DuckDB hosting

Also known stand-ins vs the paper: Actor reconstructed (not shipped upstream); fuzzy match via `difflib` instead of `fuzzywuzzy`; Explorer parse follows upstream `[Reasoning Steps]` even when App. E omits it.
