# medco

**Paper:** Text-Attributed Knowledge Graph Enrichment with Large Language Models for Medical Concept Representation  
**Authors:** Mohsen Nayebi Kerdabadi, Arya Hadizadeh Moghaddam, Chen Chen, Dongjie Wang, Zijun Yao (University of Kansas)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/mohsen-nyb/MedCo](https://github.com/mohsen-nyb/MedCo)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **MEDCO KG construction** path. Given visit-level EHR codes and a code catalog, it computes co-occurrence and next-visit statistics, keeps statistically supported pairs, asks an LLM to assign a type-constrained relation, generates node descriptions, and drops invalid, abstaining, direction-broken, or low-confidence edges.

Stages:

1. **Load** — `ehr_visits.jsonl` and `codes.jsonl`; snapshots to `loaded_visits.jsonl` and `loaded_codes.jsonl`. Unknown codes are ignored later.
2. **Evidence extraction** — visit-level co-occurrence and next-visit transitions; Laplace-smoothed conditional probabilities, PMI / tPMI, chi-square p-values, and supports → `code_marginals.jsonl`, `pair_stats.jsonl`.
3. **Evidence filtering** — a pair is kept if any of the four directed signals (`co12`, `co21`, `temp12`, `temp21`) has support ≥ `min_support`, PMI ≥ `min_pmi`, and p-value ≤ `max_p_value`. Survivors are sorted by best PMI and truncated to `max_pairs` → `filter_decisions.jsonl`, `filtered_pairs.jsonl`.
4. **LLM relation induction** — prompt `prompts/induce_relation.md` with the type-specific label inventory. Parse `predicted_relationship`, `KG_triple`, `confidence`, `reasoning` → `relation_raw.jsonl`.
5. **Node descriptions** — prompt `prompts/node_description.md` for every code that appears in a selected pair → `node_desc_raw.jsonl`. Parse failures fall back to the catalog name.
6. **Post-process + enrich** — drop parse failures, labels outside the type inventory, abstentions (`no_significant_relation`, `cannot_decide`), unrepaired direction errors, and confidence `< min_confidence`. For labels such as `treats`, repair head/tail so the drug or procedure is the head. Write enriched edges and nodes.

It does **not** download MIMIC, train LoRA + a heterogeneous GNN, or run next-visit diagnosis prediction.

## Example walkthrough (one diabetes–biguanide pair)

Real `quick.yaml` smoke run (`run-20261222-094921`). LLM relations and descriptions can vary across runs.

### 1. Load inputs

```json
{
  "patient_id": "p3",
  "visit_id": "p3_v1",
  "visit_index": 1,
  "codes": ["dx:49", "rx:A10BA"]
}
```

The fixture has 5 patients, 10 visits, and 7 codes (`dx` / `rx` / `px`). `p3` has diabetes (`dx:49`) and a biguanide (`rx:A10BA`) on both visits.

### 2. Evidence → `pair_stats.jsonl`

For `dx:49`–`rx:A10BA`, both codes appear in 2 of 10 visits and co-occur twice. Co-visit PMI is about `2.32`. Duplicate codes inside a visit are ignored (`p1_v1` lists `dx:108` twice).

### 3. Filter → `filtered_pairs.jsonl`

21 candidate pairs; 4 passed `min_support: 2` on this tiny fixture. Smoke YAML also sets `max_p_value: 1.0`, so chi-square is computed but not used as a hard cutoff. Selected pairs, highest PMI first: `dx:49`–`rx:A10BA`, `dx:108`–`rx:C09AA`, `dx:108`–`dx:98`, `dx:98`–`rx:C09AA`. Pairs such as `dx:108`–`px:45` failed for support `< 2`.

### 4. Relation induction → `relation_raw.jsonl`

```json
{
  "code1": "dx:49",
  "code2": "rx:A10BA",
  "predicted_relationship": "treats",
  "KG_triple": ["dx:49", "treats", "rx:A10BA"],
  "confidence": 95,
  "parse_ok": true
}
```

The raw triple put the diagnosis first. Stage 6 repairs `treats` so the drug is the head.

### 5. Node description → `final_nodes.jsonl`

```json
{
  "id": "rx:A10BA",
  "type": "rx",
  "name": "Biguanides",
  "p_code": 0.2,
  "description": "Biguanides, primarily metformin, are oral antihyperglycemic agents that lower blood glucose by decreasing hepatic production and improving peripheral insulin sensitivity. ..."
}
```

### 6. Post-process → `final.jsonl`

```json
{
  "head": "rx:A10BA",
  "relation": "treats",
  "tail": "dx:49",
  "confidence": 95,
  "reasoning": "Clinically, biguanides (A10BA) are first-line treatments for diabetes mellitus (49). ..."
}
```

This run kept all 4 selected pairs: three `treats` edges (`rx:A10BA`→`dx:49`, `rx:C09AA`→`dx:108`, `rx:C09AA`→`dx:98`) and one symmetric `co_occurs_with` edge (`dx:108`–`dx:98`). `run_summary.json`: `"final_nodes": 5`, `"final_edges": 4`. `px:45` and `dx:259` never entered the graph.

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

From `medco/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (10 fixture visits → pair stats → LLM relations → enriched KG)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (10 mock visits, 7 codes, `max_pairs: 4`, loosened support / p-value gates). The paper builds graphs from MIMIC-III / MIMIC-IV (about 12k–25k visits) and keeps ~106k–128k evidence-supported pairs before LLM induction. To approximate that **KG construction** path (not co-learning or evals), do the following.

### 1. Prepare EHR visits and a code catalog

Replace `ehr_visits.jsonl` with visit sequences (`patient_id`, `visit_id`, `visit_index`, `codes`). Replace `codes.jsonl` with CCS / ATC metadata (`id`, `type`, `name`, `parent_id`, `parent_name`). MIMIC extracts are not shipped here.

### 2. Restore paper-scale filters

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper / official settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| EHR | MIMIC-III / MIMIC-IV | 10 mock visits |
| Laplace `alpha` | `0.01` | `0.01` |
| support floor | `5` | `2` |
| p-value | example `0.05` | `1.0` so the tiny fixture can emit pairs |
| `min_pmi` | positive association | `0.0` |
| `min_confidence` | drop weak LLM edges | `50` |
| `max_pairs` | all surviving pairs | `4` |
| generator | paper LLM KG induction | `qwen/qwen3.5-flash-02-23` |

Raise `max_pairs` to cover every filtered pair. Point `model` at a strong medical-capable endpoint.

### 3. Prefer the official relation inventory

Type-constrained labels in this repo follow the paper / official notebook. Official code is at [mohsen-nyb/MedCo](https://github.com/mohsen-nyb/MedCo).

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- MIMIC credentialed downloads and CCS / ATC mapping
- LoRA fine-tuning of Llama-3.2-1B (or Gemma / Qwen / SmolLM backbones)
- Heterogeneous GNN co-learning and coverage-aware sampling
- Next-visit diagnosis prediction (AUPRC, Acc@k, F1)
- Clinician audit of sampled edges

Also known stand-ins vs the paper: mock EHR instead of MIMIC; smoke YAML loosens support and p-value so 10 visits can produce edges; node-description context is hard-coded as ICU+inpatient EHR in `run.py` even if `domain_desc` in YAML differs.
