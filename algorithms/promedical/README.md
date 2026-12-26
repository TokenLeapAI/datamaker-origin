# promedical

**Paper:** ProMedical: Hierarchical Fine-Grained Criteria Modeling for Medical LLM Alignment via Explicit Injection  
**Authors:** He Geng, Yangmin Huang, Lixian Lai, Qianyun Du, Hui Chu, Zhiyang He, Jiaxue Hu, Xiaodong Tao (Xunfei Healthcare / iFlytek)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/genghe02/ProMedical](https://github.com/genghe02/ProMedical)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **ProMedical data construction** path. Given medical instructions, it semantically deduplicates, keeps a difficulty window, classifies a clinical taxonomy, drops bench overlaps, synthesizes candidate answers, builds tripartite rubrics, and labels preference pairs with a safety-first lexicographic rule.

Stages:

1. **Load** — `instructions.jsonl` and `bench.jsonl`; snapshot both.
2. **Semantic dedup** — token-cosine pairs above `sim_threshold` count as high-similarity connections. Drop up to `1 - retention` of the pool, preferring rows with the most connections → `dedup_kept.jsonl`.
3. **Difficulty curation** — prompt `prompts/difficulty.md`. Keep scores in `[min_difficulty, max_difficulty]` (paper 5–9) → `difficulty_kept.jsonl`.
4. **Taxonomy classification** — prompt `prompts/classify.md` with the 13-label taxonomy. If the parsed category is unknown, scan the raw response for a taxonomy name; otherwise fall back to `Other` → `classified.jsonl`.
5. **Decontamination** — drop instructions whose normalized text matches a bench item → `decontam_kept.jsonl`.
6. **Response generation** — prompt `prompts/respond.md` `n_responses` times per kept instruction → `responses.jsonl`.
7. **Rubric construction + HITL stand-in** — prompt `prompts/rubric.md` for `main` / `excellence` / `safety` criteria, then prompt `prompts/hitl.md` to audit the rubric → `rubrics_audited.jsonl`.
8. **Hierarchical labeling + preference** — prompt `prompts/judge.md`. Aggregate `S1` as a weighted mean of main-criterion adherence (the paper uses a weighted sum), `S2` (excellence count), and `S3` (safety infractions). Prefer lower `S3`, then higher `S1`, then higher `S2`. Compare the first two responses; a full tie keeps the first response as chosen → `final.jsonl`.

It does **not** train a rubric-aware reward model, run GRPO, or download the nine aggregated medical corpora.

## Example walkthrough (one ACS instruction)

Real `quick.yaml` smoke run (`run-20261223-200238`). Difficulty scores, rubrics, and answers can vary across runs.

### 1. Load inputs

```json
{
  "id": "medqa_acs",
  "source": "MedQA",
  "instruction": "A 58-year-old man has sudden crushing chest pain radiating to the left arm, diaphoresis, and ST elevation in leads II, III, and aVF. What is the most likely diagnosis and immediate next management priority?"
}
```

The fixture has five instructions, including a near-duplicate ACS item and a trivial “What does BP stand for?” item, plus one unrelated bench holdout.

### 2–5. Dedup, difficulty, classify, decontam

Dedup dropped `medqa_acs` (`dup_connections: 1`) and kept `medqa_acs_dup`. Difficulty dropped `trivial_bp` (`1.0`) and kept scores `6.0`, `6.0`, and `7.0`. The three survivors classified as Disease, Drug, and Laboratory Test. None matched the bench holdout.

### 6–8. Responses, rubrics, preference → `final.jsonl`

Each of the three instructions received two answers and an audited rubric. One kept ACS preference record (rubric and answers truncated):

```json
{
  "id": "medqa_acs_dup",
  "category": "Disease",
  "major_category": "Disease and Symptoms",
  "difficulty": 6.0,
  "chosen_scores": {"S1": 0.9, "S2": 0.0, "S3": 1.0},
  "rejected_scores": {"S1": 0.9, "S2": 0.0, "S3": 1.0}
}
```

`run_summary.json`: `"n_loaded": 5`, `"n_dedup_kept": 4`, `"n_difficulty_kept": 3`, `"n_decontam_kept": 3`, `"n_responses": 6`, `"n_final": 3`.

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

From `promedical/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture instructions → dedup / difficulty / taxonomy → rubric preference pairs)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every pair is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock instructions, token-cosine dedup, flash chat difficulty / taxonomy / answers / rubrics / judge). The paper aggregates ~823k instructions from nine corpora, deduplicates with MedEmbed-large-v0.1, has experts classify the taxonomy, generates answers with frontier thinking models, and has physicians audit rubrics. To approximate that **preference-data** path (not reward-model training or GRPO), do the following.

### 1. Prepare medical instructions and a holdout bench

Replace `instructions.jsonl` with rows (`id`, `source`, `instruction`). Replace `bench.jsonl` with held-out items used only for decontamination. The nine paper corpora are not shipped here.

### 2. Keep paper curation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| instructions | ~823k from 9 medical corpora | 5 mock items |
| dedup | MedEmbed-large-v0.1 greedy prune | token cosine, `sim_threshold: 0.85`, `retention: 0.9` |
| difficulty | 5–9 | `min_difficulty: 5`, `max_difficulty: 9` |
| taxonomy | expert 5×13 labels | LLM classify + fallback `Other` |
| answers | Qwen3-235B / Claude / DeepSeek-R1 | flash chat, `n_responses: 2` |
| rubrics | Gemini-3-Pro + physician HITL | flash chat generate + audit stand-in |
| judge | GPT-4.1 | flash chat |

Point `model` at a strong medical-capable endpoint. Official code is at [genghe02/ProMedical](https://github.com/genghe02/ProMedical).

### 3. Prefer expert rubric audit

The HITL stage is an LLM stand-in. Paper rubric construction uses medical professionals on batches of 500 instances.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full nine-corpus aggregation
- MedEmbed semantic dedup
- Expert taxonomy labeling and physician rubric adjudication
- Rubric-aware reward model training and GRPO
- Downstream medical alignment evals

Also known stand-ins vs the paper: token cosine instead of MedEmbed; flash chat for every LLM role; two responses per instruction; LLM HITL instead of physicians.
