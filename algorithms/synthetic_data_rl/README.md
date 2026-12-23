# Synthetic Data RL

**Paper:** Synthetic Data RL: Task Definition Is All You Need  
**Authors:** Yiduo Guo, Zhen Guo, Chuanwei Huang, Zi-Ang Wang, Zekai Zhang, Haofei Yu, Huishuai Zhang, Yikang Shen (Peking University, MIT, UIUC, MIT-IBM)  
**arXiv:** [https://arxiv.org/abs/2505.17063](https://arxiv.org/abs/2505.17063)  
**GitHub:** [https://github.com/gydpku/Data_Synthesis_RL](https://github.com/gydpku/Data_Synthesis_RL)

## Pipeline description

This project implements the paper’s **data curation / synthesis** pipeline (not GRPO / TinyZero / veRL training). Given a task definition, optional demos, and a passage corpus, it extracts a domain keyword, retrieves passages (BM25), generates grounded synthetic `(input, output)` samples with majority-vote labels, adapts difficulty from base-model solvability, scores pass rates, and selects high-potential samples for RL.

Stages:

1. **Load inputs** — task definition (`task_name`, `task_description`, `input_format`, `output_format`), optional demos, and passage JSONL corpus.
2. **Domain keyword** — instructor LLM extracts a short domain keyword from the task description.
3. **Synonym expand + BM25 retrieve** — expand keywords and rank passages (`retrieved_passages.jsonl`).
4. **Sample pattern** — optional pattern summary from demos (`pattern.txt`; skipped if no demos).
5. **Initial generation** — instructor generates grounded samples with majority-vote labels (`initial.jsonl`).
6. **Classify + adapt difficulty** — base model marks each sample solved/unsolved; instructor rewrites harder/easier variants (`classified.jsonl`, `adapted.jsonl`).
7. **Score + select** — score pass rates over `scoring_samples` draws; keep the top `num_selected` high-potential samples (`scored.jsonl` → `selected.jsonl`).

## Example walkthrough (one sample)

Below is one real path from `quick.yaml` for a GSM8K-style mixture problem, through stages 1–7. Intermediate fields like `teacher_outputs` / `score_predictions` are omitted or truncated for brevity.

### 1. Load inputs

**Task definition:**

```json
{
  "task_name": "gsm8k",
  "task_description": "Solve grade-school math word problems that require multi-step arithmetic reasoning. Given a short natural-language problem, compute the numeric answer.",
  "input_format": "A single paragraph word problem stated in English.",
  "output_format": "Let's think step by step and output the final answer after \"####\"."
}
```

**Demo (optional):** Natalia / clips GSM8K-style example in `demo_examples.jsonl`.

**Passage corpus:** short arithmetic snippets in `passages/wiki_mini.jsonl` (e.g. buying/selling, mixture, rate problems).

### 2. Domain keyword → `keywords.json`

```json
{
  "domain": "math word problems",
  "keywords": [
    "math word problems",
    "mathematical word problems",
    "math story problems",
    "mathematics word problems",
    "arithmetic word problems",
    "story problems in mathematics",
    "word problems in math",
    "math word-problem exercises",
    "mathematical story problems"
  ]
}
```

### 3. BM25 retrieve → `retrieved_passages.jsonl`

```json
{
  "rank": 1,
  "score": 12.59,
  "text": "Arithmetic word problems often describe buying and selling. If a person sells n items in one month and half as many in the next month, the total sold is n + n/2."
}
```

### 4. Sample pattern → `pattern.txt`

```text
- Input: A single English paragraph stating a grade-school math word problem that requires multiple arithmetic steps.
- Output: A step-by-step natural-language solution followed by a final numeric answer after ####.
```

### 5. Initial generation → `initial.jsonl`

```json
{
  "input": "A smoothie shop mixes 2 liters of a drink that is 20% fruit juice with 3 liters of a drink that is 50% fruit juice. What percent of the resulting mixture is fruit juice?",
  "output": "First, find the amount of fruit juice in each drink:\n\n- 2 × 20% = 0.4 liters\n- 3 × 50% = 1.5 liters\n\nTotal fruit juice: 1.9 liters\nTotal mixture: 5 liters\n\nPercent fruit juice: 38%\n\n#### 38%",
  "source": "initial",
  "passage_preview": "Mixture problems: the amount of solute equals concentration times volume. Combining mixtures adds solutes and adds volumes separately.",
  "vote_answer": "38.0"
}
```

### 6. Classify + adapt → `classified.jsonl` / `adapted.jsonl`

Base model fails the mixture problem (`difficulty_status: unsolved`), so the instructor rewrites an easier variant:

```json
{
  "input": "A smoothie shop mixes 1 liter of a drink that is 20% fruit juice with 1 liter of a drink that is 40% fruit juice. What percent of the resulting mixture is fruit juice?",
  "output": "1 liter at 20% contains 0.2 liters of fruit juice.\n1 liter at 40% contains 0.4 liters of fruit juice.\n\nTotal fruit juice = 0.6 liters.\nTotal mixture = 2 liters.\n\nPercent fruit juice = 30%.\n\n#### 30%",
  "source": "easier",
  "parent_input": "A smoothie shop mixes 2 liters of a drink that is 20% fruit juice with 3 liters of a drink that is 50% fruit juice. What percent of the resulting mixture is fruit juice?",
  "parent_status": "unsolved",
  "vote_answer": "30.0"
}
```

### 7. Score + select → `scored.jsonl` / `selected.jsonl`

Pass rates over `scoring_samples=2` draws; high-potential sort picks `num_selected=2` (quick run may fill with closest-to-0.5 when no mid-band samples exist):

```json
{
  "input": "A smoothie shop mixes 2 liters of a drink that is 20% fruit juice with 3 liters of a drink that is 50% fruit juice. What percent of the resulting mixture is fruit juice?",
  "output": "...\n#### 38%",
  "source": "initial",
  "pass_rate": 0.0,
  "selected_rank": 2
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

From `synthetic_data_rl/`, pick a sample config. Each writes outputs under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (GSM8K-style fixture: 2 initial samples)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields in selected.jsonl
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `selected.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the timestamped run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 initial samples, 6 fixture passages with `passage_top_k: 3`, tiny vote/score budgets). The paper’s data-generation recipe uses **N = M = 500** samples with a large Wikipedia / WikiHow / Stack Exchange passage pool. To approximate that **data-generation** pipeline (not GRPO training), do the following.

### 1. Prepare a full passage corpus

Paper Appendix A.3 sources passages from Wikipedia, WikiHow, and Stack Exchange. Replace `io_data/input_data/passages/wiki_mini.jsonl` with a much larger JSONL directory (`text` field preferred) so BM25 can surface diverse grounding for generation. Raise `passage_top_k` toward the paper’s ~**10000** retrieval scale (or as large as your corpus allows).

### 2. Raise generation and scoring budgets

Create a new YAML (copy `quick.yaml`) and point paths at the full corpus. Paper Appendix A.3 settings vs sample defaults:

| Knob | Paper | Quick config |
| --- | --- | --- |
| `num_initial` (N) | `500` | `2` |
| `num_selected` (M) | `500` | `2` |
| `majority_votes` | `16` | `2` |
| `scoring_samples` (L) | `64` | `2` |
| `passage_top_k` | ~`10000` | `3` |
| `instructor_temperature` | `0.7` | already `0.7` |
| `base_score_temperature` | `0.7` | already `0.7` |
| `base_classify_temperature` | greedy / `0.0` | already `0.0` |

### 3. Use paper-scale models

Paper default instructor / base split:

- **Instructor (generation, rewrite, majority vote):** GPT-4o  
- **Base (classify + pass-rate scoring):** Qwen2.5-7B-Base  

Set `instructor_model` and `base_model` to matching OpenAI-compatible endpoints (OpenRouter, vLLM, etc.). The paper also shows a weaker instructor (Qwen-2.5-7B-Instruct) still works for synthesis. Prefer enough concurrency / throughput for 500 × 16 vote draws and 500+ × 64 score draws.

### 4. Task definition and optional demos

Keep the task-definition schema (`task_description`, `input_format`, `output_format`). Quick runs use `io_data/input_data/task_definition.json` (GSM8K). Paper Appendix A.5 definitions for GSM8K, MATH, GPQA, LogiQA, MedQA, MedNLI, CQA, and CFA are under `io_data/input_data/task_definitions/` — point config `task_definition` at the file you want (see [data_docs/input_data_doc.md](data_docs/input_data_doc.md)). Demos are optional but improve the sample-pattern stage. For non-GSM8K tasks, replace the numeric `####` answer comparator in `lib/gsm8k_eval.py` with a task-appropriate checker.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- GRPO / PPO / TinyZero / veRL reinforcement fine-tuning
- Full human-data RL and SFT baselines
- Benchmark evaluation (GSM8K, MATH, GPQA, MedQA, CQA, CFA, …)
- Exact Wikipedia / WikiHow / Stack Exchange dump preprocessing

Also known stand-ins vs the paper: BM25 is over a local JSONL corpus (not the full multi-source dump); `workers` is reserved and the pipeline is sequential; answer checking is GSM8K-oriented (`####` numeric extraction).
