# mds

**Paper:** Data Selection for Multi-turn Dialogue Instruction Tuning  
**Authors:** Bo Li, Shikun Zhang, Wei Ye (Peking University)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2604.07892](https://arxiv.org/abs/2604.07892)  
**GitHub:** [https://github.com/WisdomShell/MDS](https://github.com/WisdomShell/MDS)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **MDS multi-turn dialogue selection** path. Given conversations, it embeds user-query trajectories, bins them with K-means, keeps MMR candidates per bin, scores form and entity signals with an LLM, applies a form threshold, and keeps a budgeted subset ranked by entity score. Selected dialogues are then unrolled into context / answer rows.

Stages:

1. **Load and normalize** — `dialogues.jsonl`. Accept `messages`, `dialog`, or `conversation`. Drop rows with no user turn → `loaded.jsonl` and `normalized.jsonl`.
2. **Trajectory embeddings and bins** — hash user turns to 64-d vectors, weight by token length, L2-normalize, and K-means into `n_clusters` bins → `embeddings.json` and `bins.jsonl`.
3. **Global MMR candidates** — in each bin, keep about `retain_ratio` of dialogues with MMR (`lambda_mmr`), at least `min_keep_per_cluster`. If a bin has size **≤** `min_keep_per_cluster`, this stand-in currently returns no candidates for that bin → `global_candidates.jsonl`.
4. **Local turn scoring** — for each user/assistant pair, prompt `prompts/local.md` for question / answer entities and a `style_match_score` in `{0,1,2}`. Average form, paper entity (anchoring + novelty), and entity F1 → `local_turns.jsonl` and `local_scores.jsonl`.
5. **Form filter and budgeted keep** — drop dialogues with `s_form < tau_form`. Allocate `budget` across original bin sizes, then keep the top `s_entity` dialogues in each bin → `filter_decisions.jsonl` and `final.jsonl`.
6. **Unroll** — emit one row per assistant turn with the preceding context → `unrolled.jsonl`.

It does **not** download Baize / Banking corpora, train LLaMA / Qwen, or run MT-Eval.

## Example walkthrough (one SQLite vs PostgreSQL dialogue)

Real `quick.yaml` smoke run (`run-20261224-171032`). Bin assignments, MMR picks, and local scores can vary across runs.

### 1. Load inputs

```json
{
  "conv_id": "help-1",
  "messages": [
    {"role": "user", "content": "Compare SQLite and PostgreSQL for a small analytics app."},
    {"role": "assistant", "content": "SQLite is simpler for local files; PostgreSQL is better for concurrent writes and richer SQL."}
  ]
}
```

The fixture has eight dialogues: four banking (`bank-1` … `bank-4`) and four helpdesk (`help-1` … `help-4`). All eight normalized.

### 2–3. Bins and MMR → `global_candidates.jsonl`

Two bins of size 4 were formed. Global MMR kept `bank-2`, `help-1`, `help-2`, and `help-3`.

### 4–6. Local scores, budget, unroll → `final.jsonl`

All four candidates had `s_form: 2.0` and passed `tau_form: 1.0`. Budget `4` kept every candidate. One kept dialogue:

```json
{
  "conv_id": "help-1",
  "bin_id": 1,
  "local_scores": {
    "n_turns": 2,
    "s_form": 2.0,
    "s_entity": 1.075,
    "s_entity_f1": 0.25,
    "local_score": 0.625
  }
}
```

`unrolled.jsonl` wrote 8 assistant-turn rows. `run_summary.json`: `"loaded": 8`, `"normalized": 8`, `"global_candidates": 4`, `"final": 4`, `"unrolled": 8`.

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

From `mds/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 dialogues → 2 bins → MMR candidates → local scores → budget 4)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock dialogues, 2 bins, budget 4, flash chat local scorer, hashed trajectory embeddings). The paper selects 10,000 dialogues from Baize (~54k) and Banking (~67k) with `K=1000` and MiniLM embeddings. To approximate that **selection** path (not model training), do the following.

### 1. Prepare dialogue pools

Replace `dialogues.jsonl` with multi-turn rows (`conv_id`, `messages`). Full Baize / Banking dumps are not shipped here. Official selection code is at [WisdomShell/MDS](https://github.com/WisdomShell/MDS).

### 2. Raise bins and budget

Create a new YAML (copy `quick.yaml`) and point `dialogues` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| dialogues | Baize / Banking | 8 mock dialogues |
| embeddings | all-MiniLM-L6-v2 | 64-d hashed tokens |
| `n_clusters` | 1000 | `2` |
| `retain_ratio` | 0.5 | `0.5` |
| `lambda_mmr` | 0.5 | `0.5` |
| local scorer | Qwen3-8B-Instruct | `qwen/qwen3.5-flash-02-23` |
| `tau_form` | 1.0 | `1.0` |
| `budget` | 10,000 | `4` |

Raise `n_clusters` and `budget`. Point `model` at a capable instruction scorer.

### 3. Prefer sentence embeddings

This stand-in hashes tokens. Paper global selection uses MiniLM query embeddings.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full Baize / Banking download
- LoRA SFT of LLaMA3-8B / Qwen3-8B
- MT-Eval, ConsistentChat, TopDial, and Banking test evaluation

Also known stand-ins vs the paper: hashed embeddings; flash chat local scoring; `local_score` is logged but ranking uses `s_entity` after the form filter; MMR returns no candidates when a bin is no larger than `min_keep_per_cluster`.
