# Graph-S3 Instruct

**Paper:** Enhancing Agentic Textual Graph Retrieval with Synthetic Stepwise Supervision  
**Authors:** Ge Chang, Jinbo Su, Jiacheng Liu, Pengfei Yang, Yuhao Shang, Huiwen Zheng, Hongli Ma, Yan Liang, Yuanchun Li, Yunxin Liu (AIR Tsinghua, Peking University, Renmin University of China, HIT, NCEPU, GDS Holdings)  
**arXiv:** [https://arxiv.org/abs/2510.03323](https://arxiv.org/abs/2510.03323)  
**GitHub:** none (this project is built from the paper’s data-synthesis description)

## Pipeline description

This project implements the paper’s **Graph-S³** data-synthesis recipe for stepwise supervision of an agentic textual-graph retriever. Given a textual knowledge graph (triples) and MetaQA-style QA seeds, it rolls out Explore / Choose / Finish trajectories (LLM-guided and/or random), keeps answer-consistent trajectories, emits raw SFT step instances, refines each retained trajectory into a shorter golden subsequence, attaches rule-based stepwise rewards (Eq. 8), and writes SFT + RL JSONL.

Stages:

1. **Load graph + QA seeds** — triples (`head`, `relation`, `tail`) and seeds (`id`, `question`, `answers`, `question_entities`).
2. **Trajectory rollouts** — MDP over Explore Entity / Choose Relation / Finish up to `t_max` (LLM behavior model and optional random policy).
3. **Answer retention filter** — keep a trajectory only if Finish objects match ground-truth answers.
4. **Emit SFT steps** — decompose retained **raw** trajectories into `sft_steps.jsonl` (\(\mathcal{D}_{\textrm{SFT}}\)).
5. **Trajectory refinement** — construct a shorter golden subsequence + golden subgraph (\(\mathcal{R}\)).
6. **Stepwise rewards + RL emit** — attach Eq. 8 rewards on refined steps → `rl_steps.jsonl` (\(\mathcal{D}_{\textrm{RL}}\)).

It does **not** run SFT, GRPO, or interactive-retriever evaluation.

## Example walkthrough (one QA seed)

Below is one real path from `quick.yaml` for seed `metaqa_polley_years`, through stages 1–6. Intermediate fields like `model` / `generated_at` are omitted for brevity. Thoughts are truncated.

### 1. Load graph + QA seeds

Seed:

```json
{
  "id": "metaqa_polley_years",
  "question": "When were the movies directed by [Sarah Polley] released?",
  "answers": ["2006", "2011", "2012"],
  "question_entities": ["Sarah Polley"]
}
```

Relevant fixture triples (subset of `graph_triples.jsonl`):

```json
{"head": "Away from Her", "relation": "directed_by", "tail": "Sarah Polley"}
{"head": "Away from Her", "relation": "release_year", "tail": "2006"}
{"head": "Stories We Tell", "relation": "directed_by", "tail": "Sarah Polley"}
{"head": "Stories We Tell", "relation": "release_year", "tail": "2012"}
{"head": "Take This Waltz", "relation": "directed_by", "tail": "Sarah Polley"}
{"head": "Take This Waltz", "relation": "release_year", "tail": "2011"}
```

### 2–3. LLM rollout → kept trajectory

Actions: Explore Entity → Explore Entity → Finish. Predicted answers `["2006", "2012", "2011"]` match GT after normalize → **kept**.

### 4. Emit SFT steps → `sft_steps.jsonl`

```json
{
  "id": "metaqa_polley_years::raw::llm::step1",
  "seed_id": "metaqa_polley_years",
  "step": 1,
  "question": "When were the movies directed by [Sarah Polley] released?",
  "state_text": "Question: When were the movies directed by [Sarah Polley] released?\nEntities in Question: ['Sarah Polley']\nCurrent Graph State: []\nAction History: []",
  "thought": "…explore entity Sarah Polley…",
  "action": "Explore Entity",
  "objects": ["Sarah Polley"],
  "source": "raw"
}
```

```json
{
  "id": "metaqa_polley_years::raw::llm::step2",
  "seed_id": "metaqa_polley_years",
  "step": 2,
  "question": "When were the movies directed by [Sarah Polley] released?",
  "state_text": "Question: …\nCurrent Graph State: [(Away from Her, directed_by, Sarah Polley), (Stories We Tell, directed_by, Sarah Polley), (Take This Waltz, directed_by, Sarah Polley), …]",
  "thought": "…explore the directed movies to get release years…",
  "action": "Explore Entity",
  "objects": ["Away from Her", "Stories We Tell", "Take This Waltz"],
  "source": "raw"
}
```

```json
{
  "id": "metaqa_polley_years::raw::llm::step3",
  "seed_id": "metaqa_polley_years",
  "step": 3,
  "question": "When were the movies directed by [Sarah Polley] released?",
  "state_text": "Question: …\nCurrent Graph State: [(Away from Her, release_year, 2006), (Stories We Tell, release_year, 2012), (Take This Waltz, release_year, 2011), …]",
  "thought": "…finish with the release years…",
  "action": "Finish",
  "objects": ["2006", "2012", "2011"],
  "source": "raw"
}
```

### 5–6. Refine + RL rewards → `rl_steps.jsonl`

Refined length stayed 3 for this seed. Final Finish step:

```json
{
  "id": "metaqa_polley_years::refined::llm::step3",
  "seed_id": "metaqa_polley_years",
  "step": 3,
  "question": "When were the movies directed by [Sarah Polley] released?",
  "state_text": "Question: …\nCurrent Graph State: [(Away from Her, release_year, 2006), (Stories We Tell, release_year, 2012), (Take This Waltz, release_year, 2011), …]",
  "thought": "…finish with the release years…",
  "action": "Finish",
  "objects": ["2006", "2012", "2011"],
  "reward": 1.0,
  "golden_subgraph": [
    "(Away from Her, release_year, 2006)",
    "(Stories We Tell, release_year, 2012)",
    "(Take This Waltz, release_year, 2011)"
  ],
  "source": "refined"
}
```

Trajectory summary row also lands in `trajectories.jsonl` (`kept`, `raw_length`, `refined_length`, action lists).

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

From `graph_s3_instruct/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (~20 MetaQA-style triples, 2 QA seeds)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, lengths)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing record `id` values in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (~20 triples, 2 seeds, `t_max: 8`, 1 LLM + 1 random rollout per seed). The paper’s data-synthesis pipeline scales to full MetaQA / WebQSP / CWQ textual graphs (paper reports ~135k MetaQA triples) and produces thousands of SFT/RL step instances. To approximate that **data-generation** pipeline (not SFT/GRPO training or Acc/F1 eval), do the following.

### 1. Prepare full graph + QA seeds

Convert each corpus to:

- `graph_triples.jsonl` — `head`, `relation`, `tail`
- `qa_seeds.jsonl` — `id`, `question`, `answers`, `question_entities`

This repo only ships the tiny movie fixture under `io_data/input_data/`; full WebQSP / CWQ / MetaQA graphs are not included.

### 2. Raise rollout budgets

Create a new YAML (copy `quick.yaml`) and point `graph_data` / `seed_data` / outputs at the full paths. Paper settings vs sample defaults:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| Graph size | MetaQA ~135k triples / Freebase subsets | ~20 fixture triples |
| QA seeds | full train splits | 2 |
| Behavior model | GPT-4o | `qwen/qwen3.5-flash-02-23` |
| SFT / RL instances | 9,035 / 3,504 | tiny retained set |
| `t_max` | Information NOT Available | `8` |
| `llm_rollouts_per_seed` | large | `1` |
| `random_rollouts_per_seed` | yes (paper) | `1` |
| `reward_c1` / `reward_c2` | dataset-specific (INA exact) | `0.1` / `0.5` |
| `temperature` | Information NOT Available | `0.7` |
| `max_tokens` | Information NOT Available | `1024` |
| `workers` | batched | `1` (raise for throughput) |

Increase seeds and rollouts until you approach the paper’s SFT/RL instance counts.

### 3. Use paper-scale generators

Point `model` at a strong OpenAI-compatible GPT-4o-class endpoint (local vLLM or OpenRouter). Raise `workers` for throughput over seeds.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- SFT training (Sec. 3.2.1) and GRPO / RL training (Sec. 3.2.2)
- Inference-time interactive retriever eval / Acc / F1 tables
- Full WebQSP / CWQ / MetaQA corpus ingestion
- Baselines (ToG, LightRAG, G-Retriever, KG-Agent, k-hop RAG)

Also known stand-ins vs the paper: Finish `Objects` vs GT for answer matching (instead of a separate Answer(\(q,\mathcal{G}^{sub}\)) call); constructive golden-trajectory refinement instead of exhaustive \(\mathcal{F}_i\) search; random-policy sampler details are not fully specified in the paper; \(T_{\max}\), \(c_1\), \(c_2\), and temperature are quick-run defaults where the paper leaves values unspecified.
