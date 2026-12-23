# agent_trek

**Paper:** AgentTrek: Agent Trajectory Synthesis via Guiding Replay with Web Tutorials  
**Authors:** Yiheng Xu, Dunjie Lu, Zhennan Shen, Junli Wang, Zekun Wang, Yuchen Mao, Caiming Xiong, Tao Yu (University of Hong Kong / Salesforce Research)  
**arXiv:** [https://arxiv.org/abs/2412.09605](https://arxiv.org/abs/2412.09605)  
**GitHub:** [https://github.com/xlang-ai/AgentTrek](https://github.com/xlang-ai/AgentTrek)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **AgentTrek** tutorial→trajectory recipe. Given web-like candidate texts, it rule-filters tutorial candidates, labels them with an LLM, standardizes kept tutorials to a structured task, **simulates** guided replay with an LLM (no live browser), and keeps trajectories the evaluator marks successful.

Stages:

1. **Load + rule pre-filter** — JSONL `id` / `text` (optional `url`). Keep docs whose word count is in `[min_words, max_words]` and whose GUI/tutorial keyword hits meet `min_keyword_hits` (`lib/rules.py`).
2. **LLM tutorial label** — `prompts/label_tutorial.md`; parse YES/NO (`parse_yes_no`). Keep `is_tutorial is True`.
3. **Standardize** — `prompts/standardize.md`; parse JSON with `platform`, `task`, `prerequisites`, `steps`, `outcome`. Drop rows that fail to parse.
4. **Guided replay (LLM stand-in)** — `prompts/replay.md`; parse JSON `steps` plus `completed`. BrowserGym / screenshots are not run.
5. **Evaluate + filter** — `prompts/evaluate.md` at temperature 0; keep rows where `parse_success` is true.

It does **not** harvest RedPajama, train FastText, execute BrowserGym, capture screenshots, or fine-tune GUI agents.

## Example walkthrough (one tutorial candidate)

Below is one real path from `quick.yaml` for fixture `t1`. Stage 1 is deterministic. LLM labels, structured tutorials, and simulated trajectories can vary across runs.

### 1. Load + rule pre-filter → `loaded.jsonl` / `rule_kept.jsonl`

```json
{
  "id": "t1",
  "url": "https://example.com/gmail-login",
  "text": "How to sign in to Gmail step by step. First open your browser and navigate to gmail.com. Click the Sign in button. Enter your email address in the form field and click Next. Type your password and submit. You should see your inbox page with the mail list."
}
```

With `min_words: 20`, `max_words: 2000`, `min_keyword_hits: 2`, `t1` is kept (`rule_reason`: `ok:words=48,keywords=13`). On this fixture, `t1`/`t2`/`t3`/`t5` are kept; `t4` (`too_short:2`) and `t6` (`too_short:12`) are written to `rule_dropped.jsonl`.

### 2. LLM tutorial label → `labeled.jsonl`

```json
{
  "id": "t1",
  "url": "https://example.com/gmail-login",
  "text": "How to sign in to Gmail step by step. First open your browser and navigate to gmail.com. Click the Sign in button. Enter your email address in the form field and click Next. Type your password and submit. You should see your inbox page with the mail list.",
  "rule_reason": "ok:words=48,keywords=13",
  "is_tutorial": true,
  "label_raw": "YES"
}
```

On this smoke run `t3` labeled as non-tutorial; `t1`, `t2`, and `t5` continued.

### 3. Standardize → `standardized.jsonl`

```json
{
  "id": "t1",
  "platform": "Web Browser",
  "task": "Sign in to Gmail",
  "prerequisites": [
    "A web browser installed on your device",
    "An active internet connection",
    "Valid Gmail account credentials (email address and password)"
  ],
  "steps": [
    "Open your web browser.",
    "Navigate to gmail.com.",
    "Click the 'Sign in' button.",
    "Enter your email address in the form field and click 'Next'.",
    "Type your password and submit the form."
  ],
  "outcome": "You will see your inbox page with the mail list.",
  "source_text": "How to sign in to Gmail step by step. First open your browser and navigate to gmail.com. Click the Sign in button. Enter your email address in the form field and click Next. Type your password and submit. You should see your inbox page with the mail list."
}
```

### 4. Guided replay → `trajectories_raw.jsonl`

Standardized fields plus simulated steps (first step shown in full; later steps follow the same schema):

```json
{
  "trajectory_steps": [
    {
      "thought": "Initiate the task by opening the web browser to access the internet.",
      "observation": "Browser home page or new tab visible with address bar ready for input.",
      "action": "navigate('https://gmail.com')"
    }
  ],
  "completed_flag": true
}
```

This run’s `t1` trajectory had four steps, ending with `fill('#password', 'secure_password_123') / click('Next')`.

### 5. Evaluate + filter → `kept.jsonl`

Trajectory fields plus:

```json
{
  "eval_success": true,
  "eval_raw": "SUCCESS: true\nREASON: The trajectory correctly executes all tutorial steps to sign in, though the final observation does not explicitly confirm the inbox is visible."
}
```

Rows with `eval_success` other than `true` go to `filtered.jsonl`. This smoke run kept 3 trajectories and wrote no `filtered.jsonl` rows.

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

From `agent_trek/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 web-like fixtures → rule filter → label / standardize / replay / eval)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

The process exits with status 1 if no trajectory is kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short web-like texts, flash chat model, LLM-simulated replay). The paper harvests tutorials from RedPajama-scale corpora and replays them in real browsers. To approximate that **data-generation** pipeline (not agent SFT or WebArena evals), do the following.

### 1. Prepare a full candidate corpus

Replace `documents.jsonl` with harvested web texts (schema: `id`, `text`; optional `url`). Paper pre-filter uses keyword / UI / platform terms, **200–5000 words**, and tutorial-like URL patterns. This smoke config uses `min_words: 20` so the tiny fixtures can pass.

### 2. Raise collection and replay knobs

Create a new YAML (copy `quick.yaml`) and scale:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| candidates | RedPajama → ~23,430 tutorials / 10,398 successful trajectories | 6 fixtures |
| length filter | 200–5000 words | `min_words: 20`, `max_words: 2000` |
| tutorial classifier | LLM labels (GPT-4o mini) then FastText | LLM YES/NO only |
| standardize / replay / eval | GPT-4o mini + VLM in BrowserGym | flash chat; LLM-simulated replay |
| `max_tokens` | long structured tutorials / trajectories | `1024` |

Point `model` at a strong OpenAI-compatible endpoint. Replay still will not open a real browser in this package.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- RedPajama harvest, URL heuristics, and FastText training / inference
- BrowserGym / Chromium guided replay, HTML / screenshot observations, Playwright actions
- VLM agent + VLM evaluator on live sites
- Agent SFT and WebArena / ScreenSpot / Mind2Web evals
- Official AgentTrek training and environment setup from the upstream repo

Also known stand-ins vs the paper: smoke word-count thresholds; keyword list instead of the paper’s full heuristic; LLM-simulated replay instead of BrowserGym.
