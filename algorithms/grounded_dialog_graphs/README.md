# grounded_dialog_graphs

**Paper:** A First Step towards Dialog Simulation with Grounded Dialog Graphs  
**Authors:** Michael Ginn, Matt Pauk, Tava Reese, Sameer Gupta, Giuseppe Castellucci, Kevin Small, Alessandro Moschitti, Derek Palmer, Martha Palmer, Alexis Palmer, Maria Leonor Pacheco (University of Colorado Boulder / Amazon)  
**Venue:** CODI-CRAC 2026  
**Paper page:** [https://aclanthology.org/2026.codi-1.11/](https://aclanthology.org/2026.codi-1.11/)  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **grounded dialog graph** simulation path. Given Stack Exchange-style posts, it keeps high-vote, long-answer threads, decomposes questions and answers into typed statements, builds a dialog graph, and traverses that graph into a multi-turn transcript.

Stages:

1. **Load and filter posts** — keep posts whose top answer has votes ≥ the `vote_percentile` threshold of the fixture and at least `min_answer_sentences` sentences.
2. **Decompose statements** — LLM splits the question and top answer; drop `meta` / `anecdote` / `subquestion`; keep one main question node.
3. **Build graphs** — LLM proposes precedence / rhetorical edges over core question-answer nodes; optional background / belief nodes are attached; invalid edges are sanitized.
4. **Traverse and generate** — write the opening user question, answer the main subtree, then sample follow-ups until a geometric stop (`stop_prob`), an empty queue, or `max_followups`.

It does **not** download Stack Exchange dumps, run GPT-5.2, or train models.

## Example walkthrough (one cooking post)

Real `quick.yaml` smoke run (`run-20261224-190258`). Decomposition, graphs, and turns can vary across runs.

### 1. Load and filter

The fixture has 4 cooking posts. The 90th-percentile vote threshold was `55.0`. `cook-steak` and `cook-rice` were kept. `cook-lowvote` failed on votes (`2`). `cook-short` failed on votes (`40` < `55`) even though its answer is also short.

```json
{
  "post_id": "cook-steak",
  "site": "cooking",
  "question": "I usually dampen my steaks before cooking. I'm using a cast iron pan. I thought steaks should be wet so they remain juicy. My steaks keep coming out sort of mushy. Why don't my steaks have a good char?",
  "answers": [
    {"votes": 55, "text": "The most common issue is insufficient heat. Overcrowding the pan is another possible issue. ..."}
  ]
}
```

### 2–3. Statements and graph → `graphs.jsonl`

`cook-steak` decomposed into background / belief / question nodes plus answer claims. The graph had 10 nodes and 12 edges, including claims about heat, moisture, drying the steak, and leaving space in the pan.

### 4. Traverse → `final.jsonl`

The steak dialog had 4 turns: opening user question, assistant answer on heat and moisture, a follow-up about overcrowding, and a short assistant reply. The traversal stopped on the geometric draw (`stop_prob: 0.2`). `cook-rice` produced a 2-turn dialog.

```json
{
  "post_id": "cook-steak",
  "turns": [
    {"speaker": "User", "text": "I usually dampen my steaks before cooking them in a cast iron pan, but they keep coming out mushy. Why don't my steaks have a good char?", "node_ids": [6, 7, 9, 0]},
    {"speaker": "Assistant", "text": "The most common issue causing poor char is insufficient heat. Additionally, excess moisture on the steak causes it to steam rather than sear, resulting in a mushy texture. To fix this, you should pat the steak dry and preheat the pan until it is very hot.", "node_ids": [1, 3, 4]},
    {"speaker": "User", "text": "what if i put multiple steaks in the pan at once", "node_ids": [5]},
    {"speaker": "Assistant", "text": "If you put multiple steaks in the pan at once, make sure to leave space between them so that moisture can escape as steam.", "node_ids": [5]}
  ]
}
```

`run_summary.json`: `"loaded": 4`, `"filtered": 2`, `"graphs": 2`, `"final": 2`, `"vote_threshold": 55.0`.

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

From `grounded_dialog_graphs/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 cooking posts → 2 kept → graphs → multi-turn dialogs)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock cooking posts, flash chat model, at most 3 follow-ups). The paper filters Stack Exchange Cooking, uses GPT-5.2 for every generation step, and evaluates 105 dialogs. To approximate that **simulation** path (not human Gricean annotation), do the following.

### 1. Prepare Stack Exchange posts

Replace `posts.jsonl` with rows (`post_id`, `question`, `answers[].text`, `answers[].votes`). Full Stack Exchange dumps are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `posts` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| source | Stack Exchange Cooking | 4 mock posts |
| vote filter | top 90th percentile | `vote_percentile: 90` on the fixture |
| answer length | top answer ≥ 6 sentences | `min_answer_sentences: 6` |
| generator | GPT-5.2 | `qwen/qwen3.5-flash-02-23` |
| `stop_prob` | 0.2 | `0.2` |
| follow-ups | geometric length | `max_followups: 3` |
| `max_tokens` | long graph / dialog JSON | `2048` |

Keep the paper vote, length, and stop settings. Point `model` at a strong OpenAI-compatible endpoint. Raise `max_followups` if you want longer geometric conversations.

### 3. Prefer a strong generation endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full Stack Exchange dump download
- Human Gricean annotation and LLM-as-judge evaluation
- DPO / RLHF post-training mentioned as future work

Also known stand-ins vs the paper: flash chat model; a 4-post cooking fixture; a hard follow-up cap on top of the geometric stop; fallback trees when graph JSON fails to parse.
