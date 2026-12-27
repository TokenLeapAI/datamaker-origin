# medssr

**Paper:** Eliciting Medical Reasoning with Knowledge-enhanced Data Synthesis: A Semi-Supervised Reinforcement Learning Approach  
**Authors:** Haolin Li, Shuyang Jiang, Ruipeng Zhang, Jiangchao Yao, Ya Zhang, Yanfeng Wang (Fudan University / Shanghai AI Laboratory / Shanghai Jiao Tong University)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2604.11547](https://arxiv.org/abs/2604.11547)  
**GitHub:** [https://github.com/tdlhl/MedSSR](https://github.com/tdlhl/MedSSR)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **MedSSR knowledge-enhanced question synthesis** path. Given seed questions, a small medical corpus, and a rare-disease list, it keeps reasoning seeds, optionally retrieves rare-disease notes, synthesizes multiple-choice questions, and writes majority-vote pseudo-labels from offline rollouts.

Stages:

1. **Load** — `seeds.jsonl`, `corpus.jsonl`, and `rare_diseases.json` → `loaded_seeds.jsonl`, `corpus.jsonl`, and `rare_diseases.json`.
2. **Reasoning seed filter** — prompt `prompts/filter.md`. Keep seeds whose response is tagged `<Reasoning>` rather than `<Memorization>` → `seed_filter.jsonl` and `reasoning_seeds.jsonl`. If fewer than two reasoning seeds remain, the run exits with code 1.
3. **Distribution-controlled synthesis** — draw `n_synth` items. Sample two reasoning seeds. Draw `rho`; if `rho < alpha`, pick a rare disease and retrieve `retrieve_k` corpus rows with lexical / hashed-embedding `top_k`, then prompt `prompts/synth_knowledge.md`. Otherwise prompt `prompts/synth_plain.md`. Retry parse once → `retrieval.jsonl` and `synthetic_raw.jsonl`.
4. **Offline majority-vote labels** — for each synthetic question, sample `rollouts` answers at `rollout_temperature` with `prompts/answer.md`. Extract A–E choices and keep the majority letter. A single parseable letter is enough; the runner does not require unanimous votes → `rollouts.jsonl` and `votes.jsonl`.
5. **Dedup** — drop later questions whose lowercased whitespace-normalized text was already kept → `dedup_decisions.jsonl` and `final.jsonl`.

It does **not** train Qwen / Llama with GRPO, download PubMed / StatPearls, or evaluate MedQA / ReDis-QA.

## Example walkthrough (one cystic-fibrosis item)

Real `quick.yaml` smoke run (`run-20261224-171044`). Seed filters, retrieved notes, and majority votes can vary across runs.

### 1. Load inputs

```json
{
  "id": "seed-3",
  "question": "A child has recurrent sinopulmonary infections, situs inversus, and in..."
}
```

The fixture has five seeds, four corpus notes (`kb-wilson`, `kb-gaucher`, `kb-cystic`, `kb-aorta`), and three rare-disease names.

### 2–3. Filter and synthesize → `synthetic_raw.jsonl`

Four seeds were tagged reasoning; `seed-5` was dropped as memorization. `alpha: 0.5` marked `syn-1` and `syn-3` as rare. `syn-1` retrieved `kb-cystic` and `kb-gaucher` for Cystic fibrosis.

### 4–5. Majority vote → `final.jsonl`

Each of the three synthetic questions received two matching rollouts. `syn-1` and `syn-2` used options A–D; `syn-3` used A–E. One kept record:

```json
{
  "id": "syn-1",
  "y_majority": "C",
  "votes": {"C": 2},
  "rare_disease": "Cystic fibrosis",
  "retrieved_ids": ["kb-cystic", "kb-gaucher"],
  "seed_ids": ["seed-3", "seed-4"]
}
```

`run_summary.json`: `"seeds": 5`, `"reasoning_seeds": 4`, `"synthetic": 3`, `"labeled": 3`, `"final": 3`.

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

From `medssr/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 seeds → reasoning filter → 3 synthetic MCQs → 2-rollout majority vote)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If fewer than two reasoning seeds remain, or `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock seeds, 3 synthetic questions, `alpha: 0.5`, 2 rollouts, flash chat generator / voter). The paper synthesizes 43K questions with GPT-4.1, retrieves with MedCPT, and votes with `G=8` policy rollouts. To approximate that **data-synthesis** path (not GRPO training), do the following.

### 1. Prepare seeds, corpus, and rare diseases

Replace the three input files with seed questions (`id`, `question`), knowledge notes (`id`, `title`, `text`), and a rare-disease name list. Full medical corpora and the 43K sets are not shipped here. The official repository is [tdlhl/MedSSR](https://github.com/tdlhl/MedSSR); it currently documents training / eval launchers rather than this synthesis stand-in.

### 2. Raise synthesis and rollout knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds / corpus | medical reasoning sets + PubMed / Wiki / StatPearls / textbooks | 5 seeds, 4 notes |
| generator | GPT-4.1 | `qwen/qwen3.5-flash-02-23` |
| retriever | MedCPT | lexical overlap + hashed cosine |
| rare-disease content | paper optimum about 25% | `alpha: 0.5` injection probability |
| `retrieve_k` | 4 | `2` |
| `n_synth` | 43K | `3` |
| `rollouts` | 8 | `2` |

Raise `n_synth` and `rollouts`. Point `model` at a strong medical generator. The voter currently uses the same `model` as synthesis.

### 3. Prefer a dense retriever

This stand-in ranks notes by title hit, token overlap, and hashed cosine. Paper retrieval uses MedCPT.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- 43K synthetic + 43K real training mix
- Self-supervised then supervised GRPO
- MedQA / ReDis-QA / RareDis-Sub evaluation
- Physician review of synthetic questions

Also known stand-ins vs the paper: flash chat for filter, synthesis, and voting; lexical retrieval instead of MedCPT; two rollouts instead of eight; smoke `alpha: 0.5` rather than the paper’s roughly 25% rare-disease content target. Seed `gold` / `name` fields are unused.
