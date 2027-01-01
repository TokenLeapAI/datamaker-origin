# condor

**Paper:** Condor: Enhance LLM Alignment with Knowledge-Driven Data Synthesis and Refinement  
**Authors:** Maosong Cao, Taolin Zhang, Mo Li, Chuyu Zhang, Yunxin Liu, Haodong Duan, Songyang Zhang, Kai Chen (Shanghai AI Laboratory / Tsinghua University)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/InternLM/Condor](https://github.com/InternLM/Condor)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s Condor Void + Condor Refine path. Given optional social tags, it builds a small World Knowledge Tree, synthesizes Easy / Medium / Hard questions for selected leaves and tasks, writes an initial answer, critiques that answer, and exports the refined SFT row.

Stages:

1. **Load social tags** — `social_tags.jsonl` (`path`, `theme`, `source`).
2. **World Knowledge Tree** — prompt `prompts/roots.txt` for `n_roots` roots. If `max_depth ≥ 2`, prompt `prompts/expand.txt` and keep at most two children per root. Append the social tags. Leaves are tags with `depth ≥ 2`. Shuffle and keep the first `n_leaves`.
3. **Question synthesis** — for each kept leaf and each task, prompt `prompts/question.txt`. Parse `[Easy|Medium|Hard] [Question Start] ... [Question End]`.
4. **Void responses** — prompt `prompts/answer.txt` and store `void_output`.
5. **Critique and refine** — prompt `prompts/critique.txt`, then `prompts/refine.txt`. Parse critique and improved-answer spans when the paper markers are present.
6. **Export** — write the refined rows to `final.jsonl`.

It does **not** grow a depth-3 tree, cover all seven paper tasks on the smoke config, or train an SFT model.

## Example walkthrough (leaf Interview Preparation Strategies)

Real `quick.yaml` smoke run (`run-20261224-142041`). Tree tags and generated questions can vary across runs.

### 1–2. Load tags and build the tree

Social tags were `Artificial Intelligence-Deep Learning` and `Healthcare-Fitness`. Generated roots were `Health & Wellness` and `Career Development`. Expansion produced children such as `Interview Preparation Strategies`. After adding social tags, the pool had 8 tags; `n_leaves: 2` selected `Interview Preparation Strategies` and `Mental Health & Mindfulness`.

### 3. Question synthesis → `questions.jsonl`

Two leaves × two tasks (`Daily Chat`, `Creation`) produced 12 questions, three difficulties each. One Easy daily-chat item:

```json
{
  "id": "q1",
  "theme": "Interview Preparation Strategies",
  "path": "Career Development-Interview Preparation Strategies",
  "task": "Daily Chat",
  "difficulty": "Easy",
  "instruction": "Hey, I've been feeling a bit nervous about my upcoming job interview next week. Do you have any simple tips on how to stay calm and make a good first impression when you walk in?"
}
```

### 4–6. Void, critique, refine → `final.jsonl`

Each question received a void answer, a structured critique, and a refined `output`. `final.jsonl` keeps the full refined row, including `void_output` and `critique`.

`run_summary.json`: `"tags": 8`, `"leaves": 2`, `"questions": 12`, `"void": 12`, `"final": 12`.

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

From `condor/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 roots → 2 leaves × 2 tasks → void / refine)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 roots, depth 2, 2 leaves, 2 tasks, flash chat generator). The paper grows a deeper World Knowledge Tree and synthesizes about 200K Q&A pairs. To approximate that **SFT-synthesis** path (not training), do the following.

### 1. Prepare social tags

Replace `social_tags.jsonl` with hierarchical Zhihu / Reddit-style tags (`path`, `theme`, `source`). Official code is at [InternLM/Condor](https://github.com/InternLM/Condor). The 20K Condor SFT release is not shipped here.

### 2. Raise tree and task knobs

Create a new YAML (copy `quick.yaml`) and point `social_tags` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| tree depth | 3 | `max_depth: 2` |
| children per expand | recursive expansion | at most 2 children |
| tasks | 7 chat tasks | `Daily Chat`, `Creation` |
| difficulty | Easy / Medium / Hard | same three labels |
| scale | ~200K Void rows, then refine | 12 smoke rows |
| generator | single Condor model | `qwen/qwen3.5-flash-02-23` |

The current runner expands only one level even if `max_depth` is raised above 2. Add the remaining paper tasks (`Role Playing`, `Domain QA`, `Given Material Processing`, `Response Format Control`, `View`) in YAML if you want broader coverage. Point `model` at a strong generator.

### 3. Prefer a deeper tree

This stand-in is a two-level tree plus a handful of social leaves.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Depth-3 World Knowledge Tree construction at paper scale
- 200K Condor Void generation
- SFT alignment training and chat evals

Also known stand-ins vs the paper: two-child expansion cap; two smoke tasks; flash chat model; `final.jsonl` keeps critique and void fields rather than a stripped instruction / output pair.
