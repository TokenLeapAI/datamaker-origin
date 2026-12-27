# deepmed

**Paper:** DeepMed: Building a Medical DeepResearch Agent via Multi-hop Med-Search Data and Turn-Controlled Agentic Training & Inference  
**Authors:** Zihan Wang, Hao Wang, Shi Feng, Xiaocui Yang, Daling Wang, Yiqun Zhang, Jinghao Lin, Xiaozhong Ji, Haihua Yang (Northeastern University / ByteDance)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2601.18496](https://arxiv.org/abs/2601.18496)  
**GitHub:** [https://github.com/wzhwzhwzh0921/DeepMed](https://github.com/wzhwzhwzh0921/DeepMed) (the ACL PDF does not print this URL)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **DeepMed data-synthesis** path. Given seed entities, cached pages, and existing medical QA, it summarizes entities, builds multi-hop chains, obfuscates names, generates questions, filters by quality and pass@k, curates a hard subset, and writes ASFT-style rows plus hard ARL items.

Stages:

1. **Load** — `seeds.jsonl`, `pages.jsonl`, and `existing_qa.jsonl` → `loaded_*.jsonl`.
2. **Entity summaries** — for each page entity, retrieve matching pages or the top-2 lexical hits, then prompt `prompts/summarize.md` → `entity_summaries.jsonl`.
3. **Multi-hop chains** — start from the first `n_chains` seeds. For `hop_length - 1` hops, prompt `prompts/next_hop.md`. If the next entity is not an unused candidate, fall back to the first remaining entity → `chains.jsonl`.
4. **Obfuscation and QA** — prompt `prompts/obfuscate.md` per entity and strip leftover entity names, then prompt `prompts/generate_qa.md` → `obfuscated.jsonl` and `synth_raw.jsonl`.
5. **Quality filter** — prompt `prompts/quality.md`. Keep items that are sound, non-empty, and do not leak a chain entity or the answer into the question → `quality_decisions.jsonl`.
6. **pass@k difficulty filter** — answer each kept question `n_trials` times with two lexical page hits. Keep items with **≤ 1** correct trial → `passk_decisions.jsonl` and `synth_kept.jsonl`.
7. **Hard medical QA filter** — answer existing QA tool-free. Drop items with tool-free accuracy **> 0.5**. Otherwise keep only items with **zero** tool-assisted correct trials → `hard_decisions.jsonl` and `hard_kept.jsonl`. Paper hard filtering uses tool accuracy **> 25%**; this stand-in is stricter.
8. **Trajectory synthesis** — answer each `synth_kept` item once with search snippets. Keep correct trajectories as `split: asft`. If no ASFT row survives, fall back to quality-kept synthetic questions without trajectories. Append `hard_kept` rows as `split: arl_hard` → `trajectories.jsonl` and `final.jsonl`.

It does **not** crawl the live web, train Qwen3-14B with ASFT / GRPO, or run the over-evidence monitor.

## Example walkthrough (one AMPK chain)

Real `quick.yaml` smoke run (`run-20261224-172331`). Chains, obfuscations, and pass@k outcomes can vary across runs.

### 1. Load inputs

```json
{"id": "seed-1", "name": "Metformin", "kind": "drug"}
```

The fixture has two seeds, six cached pages, and five existing QA items.

### 2–4. Summaries, chains, questions → `synth_raw.jsonl`

Two 3-hop chains were built: `Metformin → Hepatic gluconeogenesis → AMPK` and `Asthma → Albuterol → Beta-2 receptor`. Both questions hid the chain names.

### 5–8. Filters and fallback → `final.jsonl`

Both synthetic questions passed quality. Both were answered correctly on 2/2 pass@k trials, so `synth_kept` was empty. The ASFT fallback therefore wrote the two quality-kept questions **without** trajectories. Hard filtering kept only `qa-cache-only`.

```json
{
  "id": "syn-seed-1",
  "split": "asft",
  "answer": "AMPK",
  "chain": ["Metformin", "Hepatic gluconeogenesis", "AMPK"]
}
```

`run_summary.json`: `"chains": 2`, `"quality_kept": 2`, `"synth_kept": 0`, `"hard_kept": 1`, `"final": 3`.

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

From `deepmed/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 seeds → 3-hop chains → obfuscated QA → quality / pass@k / hard filters)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 seeds, 6 cached pages, 2-trial filters, flash chat synthesizer). The paper caches 67k entity descriptions and 200k pages, synthesizes 5,437 ASFT questions, and keeps 6,304 hard ARL items. To approximate that **data-synthesis** path (not agent training), do the following.

### 1. Prepare seeds, pages, and existing QA

Replace the three input files with seed entities (`id`, `name`), cached pages (`id`, `entity`, `url`, `text`), and existing QA (`id`, `question`, `answer`, optional `options`). Live web crawls and MedQA dumps are not shipped here. Public code is at [wzhwzhwzh0921/DeepMed](https://github.com/wzhwzhwzh0921/DeepMed).

### 2. Raise chain and trial knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds / pages | 50 common drugs / diseases + web cache | 2 seeds, 6 pages |
| synthesizer | Gemini-2.5-pro | `qwen/qwen3.5-flash-02-23` |
| quality judge | GPT-5 | same flash chat model |
| `hop_length` | multi-hop chains | `3` |
| pass@k | Qwen-14B, 4 trials, keep 0–1 correct | 2 trials, keep ≤ 1 correct |
| hard filter | tool-free > 50% or tool > 25% dropped | tool-free > 50% or any tool success dropped |

Raise `n_chains` and `n_trials`. Point `model` at a strong medical model.

### 3. Prefer live search

This stand-in ranks cached pages by token overlap. Paper synthesis uses Search and Visit tools.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Live web collection
- ASFT and difficulty-aware GRPO
- Over-evidence monitor at inference
- Seven medical benchmark evaluations

Also known stand-ins vs the paper: cached pages and lexical search; flash chat for every role; pass@k keep rule uses ≤ 1 correct even when `n_trials` is 2; hard keep requires zero tool successes; ASFT fallback writes questions without trajectories when pass@k keeps none.
