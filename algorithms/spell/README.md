# spell

**Paper:** SPELL: Self-Play Reinforcement Learning for Evolving Long-Context Language Models  
**Authors:** Ziyi Yang, Weizhou Shen, Chenliang Li, Ruijun Chen, Fanqi Wan, Ming Yan, Xiaojun Quan, Fei Huang (Sun Yat-sen University / Tongyi Lab)  
**arXiv:** [https://arxiv.org/abs/2509.23863](https://arxiv.org/abs/2509.23863)  
**GitHub:** [https://github.com/yangzy39/SPELL](https://github.com/yangzy39/SPELL) (prompts; this package is the data-synthesis loop, not RL training)

## Pipeline description

This project implements the paper’s **label-free long-context QA synthesis** loop. Given document clusters, a shared OpenAI-compatible model plays questioner, responder, and verifier: it asks a multi-hop question over a subset of documents, discards questions answerable without the documents, samples a responder group over the full cluster (including distractors), verifies answers against the reference, and keeps solvable pairs. A Gaussian questioner-reward proxy is logged for the kept rows.

Stages:

1. **Load clusters** — `clusters.jsonl` rows with `id`, optional `task`, and `documents: [{id, text}, …]`. Cap at `max_clusters`. Skip clusters with fewer than 2 documents.
2. **Questioner** — first `n_question_docs` documents; use history prompt when prior kept QAs exist (`history_size`).
3. **Grounding filter** — answer the question with no documents; discard if the no-doc answer matches the reference (question is not grounded).
4. **Responder group** — `group_size` answers over the full cluster.
5. **Verifier majority** — `verifier_votes` equivalence votes per response vs the reference answer.
6. **Keep / filter** — keep if at least one response is majority-correct; else filter. Emit `kept.jsonl` and a Gaussian reward peaking near success rate 0.5.

It does **not** run GRPO / VeRL self-play training, or Ultra-Fineweb / DocMath at paper scale.

## Example walkthrough (one document cluster)

Below is one real path from `quick.yaml` for cluster `cluster_aurora`. Document selection in stage 1 is deterministic on the fixture. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "cluster_aurora",
  "task": "general_qa",
  "documents": [
    {"id": "d1", "text": "Aurora City opened a riverside park in 2019. The park covers 12 hectares and includes a bike path along the river."},
    {"id": "d2", "text": "In 2021, Aurora City added a community library next to the riverside park. The library has 40,000 books and offers free evening classes."},
    {"id": "d3", "text": "A 2023 tourism report said Aurora City attracted 1.2 million visitors. The riverside park was listed among the top three attractions."}
  ]
}
```

With `n_question_docs: 2`, the questioner sees `d1` and `d2`. The responder sees the full cluster, so `d3` is a distractor document.

### 2. Questioner → `questions.jsonl`

The first cluster uses `prompts/questioner.md` because history is empty. Later clusters use `prompts/questioner_with_history.md` once kept QAs exist.

```json
{
  "cluster_id": "cluster_aurora",
  "question": "How many years passed between the opening of Aurora City's riverside park and the addition of the community library next to it?",
  "answer": "2 years",
  "question_docs": ["d1", "d2"]
}
```

### 3. Grounding filter → `grounding.jsonl`

```json
{
  "cluster_id": "cluster_aurora",
  "question": "How many years passed between the opening of Aurora City's riverside park and the addition of the community library next to it?",
  "ref_answer": "2 years",
  "no_doc_answer": "The information required to determine the number of years between the opening of Aurora City's riverside park and the addition of the community library next to it is not available in my knowledge base, as \"Aurora City\" is a generic name used by many municipalities (e.g., in Colorado, Illinois, Florida, etc.), and no specific historical dates for these events were provided or universally recognized without further context",
  "ungrounded": false
}
```

If `ungrounded` is true, the cluster is written to `filtered.jsonl` with `reason: ungrounded` and later stages are skipped.

### 4–5. Responder + verifier → `responses.jsonl` / `verifications.jsonl`

With `group_size: 2` and `verifier_votes: 2`:

```json
{
  "cluster_id": "cluster_aurora",
  "g": 0,
  "answer": "2 years",
  "question": "How many years passed between the opening of Aurora City's riverside park and the addition of the community library next to it?"
}
```

```json
{
  "cluster_id": "cluster_aurora",
  "g": 0,
  "response": "2 years",
  "votes": [true, true],
  "majority_correct": true
}
```

### 6. Keep → `kept.jsonl`

```json
{
  "cluster_id": "cluster_aurora",
  "question": "How many years passed between the opening of Aurora City's riverside park and the addition of the community library next to it?",
  "answer": "2 years",
  "responses": ["2 years", "2 years"],
  "correct_flags": [true, true],
  "success_rate": 1.0,
  "questioner_gaussian_reward": 0.011108996538242306,
  "question_docs": ["d1", "d2"],
  "all_docs": ["d1", "d2", "d3"]
}
```

The second fixture cluster is `cluster_harbor` (`h1`–`h3`). `quick.yaml` sets `max_clusters: 2`, so both clusters run. On this smoke run `cluster_harbor` was filtered as incorrect (`success_rate: 0.0`). `run_summary.json` records counts and the final history list.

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

From `spell/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture clusters → questioner / grounding / responder / verifier)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Per-cluster LLM or parse failures are logged; other clusters continue. Exit code 1 if no pairs are kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 mock clusters, `group_size: 2`, `verifier_votes: 2`, `n_question_docs: 2`, `history_size: 2`, flash chat model). The paper’s self-play loop uses larger groups and longer document sets. To approximate that **data-generation** pipeline (not GRPO training), do the following.

### 1. Prepare full document clusters

Replace `clusters.jsonl` with Ultra-Fineweb / DocMath-style clusters (schema: `id`, optional `task`, `documents: [{id, text}, …]`). Full corpora are not shipped.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`). Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| docs | Ultra-Fineweb / DocMath clusters | 2 mock clusters |
| \(G\) | 8 | `group_size: 2` |
| verifier votes | \(G\) | `verifier_votes: 2` |
| \(m\) question docs | 5 | `n_question_docs: 2` |
| history \(L\) | 3 | `history_size: 2` |
| policy | single trained LLM | shared OpenAI-compatible model (`qwen/qwen3.5-flash-02-23`) |
| `max_clusters` | full cluster set | `2` |
| `max_tokens` | long-context answers | `800` |

Raise `group_size`, `verifier_votes`, `n_question_docs`, `history_size`, `max_clusters`, and token budgets; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. Grounding and verifier calls in this package use hardcoded `temperature=0.0` and `max_tokens=256`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- GRPO / VeRL self-play training and policy updates
- Ultra-Fineweb / DocMath corpus construction at scale
- Long-context model evals reported in the paper

Also known stand-ins vs the paper: one shared flash chat model for all roles; tiny group / vote / history counts; heuristic answer match for the grounding filter instead of a learned judge.
