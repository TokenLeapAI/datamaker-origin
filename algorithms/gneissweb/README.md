# gneissweb

**Paper:** GneissWeb: Preparing High Quality Data for LLMs at Scale  
**Authors:** Hajar Emami Gohari, Swanand Ravindra Kadhe, Syed Yousaf Shah, Constantin Adam, Abdulhamid Adebayo, Praneet Adusumilli, Farhan Ahmed, Nathalie Baracaldo Angel, Santosh Subhashrao Borse, Yuan-Chi Chang, Xuan-Hong Dang, Nirmit Desai, Revital Eres, Ran Iwamoto, Alexei Karve, Yan Koyfman, Wei-Han Lee, Changchang Liu, Boris Lublinsky, Takuyo Ohko, Pablo Pesce, Maroun Touma, Shiqiang Wang, Shalisha Witherspoon, Herbert Woisetschlager, David Wood, Kun-Lung Wu, Issei Yoshida, Syed Zawad, Petros Zerfos, Yi Zhou, Bishwaranjan Bhattacharjee (IBM Research)  
**arXiv:** [https://arxiv.org/abs/2502.14907](https://arxiv.org/abs/2502.14907)  
**GitHub:** [https://github.com/IBM/data-prep-kit](https://github.com/IBM/data-prep-kit) (GneissWeb recipe notebook; this project is a fixture-scale stand-in aligned with the paper / IBM data-prep-kit notes)

## Pipeline description

This project implements a **heuristic stand-in** of the paper’s **GneissWeb** recipe. Given web documents, it flags later copies that share a long token-window fingerprint, annotates category / McAlpine-EFLAW readability / TokensPerChar / quality scores, then applies Ensemble Rule 5 and writes kept / filtered JSONL.

Stages:

1. **Load documents** — JSONL with `id`, `text`.
2. **Exact-substring dedup stand-in** — for docs with at least `dedup_min_tokens` whitespace tokens, fingerprint the first `dedup_min_tokens` tokens; later docs that share a fingerprint are flagged (`exact_substring_dedup`).
3. **Annotate** — keyword category (`science` / `education` / `technology` / `medical` / `other`), McAlpine-EFLAW readability, TokensPerChar, and heuristic `phi_dclm` / `phi_cosmo` quality scores.
4. **Ensemble Rule 5** — keep if quality (DCLM **or** Cosmo above threshold) **and** (readability below the category threshold **or** TokensPerChar inside the category band). Dedup hits are dropped before Rule 5.
5. **Emit** — `annotations.jsonl` plus `kept.jsonl` / `filtered.jsonl`.

The default `quick.yaml` run is LLM-free. It does **not** process FineWeb-15T, train fastText / WatsonNLP labelers, run a suffix-array substring index, or train the paper’s 1.4B ablation models.

## Example walkthrough (one kept doc, one filtered doc)

Real `quick.yaml` smoke run (`run-20261223-054118`). No LLM.

### 1. Load inputs

```json
{
  "id": "edu_photosynthesis",
  "text": "Photosynthesis is the process by which green plants convert light energy into chemical energy. Chlorophyll absorbs sunlight. Carbon dioxide and water are transformed into glucose and oxygen through enzymatic reactions in the chloroplast. Students learn these steps in biology class across many schools."
}
```

```json
{
  "id": "spam_repeat",
  "text": "BUY BUY BUY CLICK NOW $$$$ BUY BUY BUY CLICK NOW $$$$ ..."
}
```

The fixture has eight short web-style rows.

### 2–4. Dedup + annotate + Rule 5

`edu_photosynthesis` is kept (education category, quality and readability pass):

```json
{
  "id": "edu_photosynthesis",
  "text": "Photosynthesis is the process by which green plants convert light energy into chemical energy. ...",
  "category": "education",
  "category_scores": {"science": 3.0, "education": 4.0, "technology": 0, "medical": 0},
  "readability": 13.0,
  "tokens_per_char": 0.1423841059602649,
  "n_tokens": 43,
  "phi_dclm": 0.8,
  "phi_cosmo": 0.5,
  "dedup_hit": false,
  "keep": true,
  "reason": "quality=True read_ok=True tpc_ok=True cat=education"
}
```

`spam_repeat` is filtered:

```json
{
  "id": "spam_repeat",
  "category": "other",
  "readability": 360.0,
  "tokens_per_char": 0.2222222222222222,
  "phi_dclm": 0.0001,
  "phi_cosmo": 0.001,
  "keep": false,
  "reason": "quality=False read_ok=False tpc_ok=True cat=other"
}
```

`dup_copy` is filtered as `exact_substring_dedup` against `dup_source`. On this fixture the run kept `edu_photosynthesis`, `tech_api`, `medical_note`, `general_news`, `dup_source` and filtered `spam_repeat`, `extreme_symbols`, `dup_copy` (`run_summary.json`: `"docs": 8`, `"kept": 5`, `"dedup": 1`).

## Prerequisites

- Python 3.10+
- No API key for the default quick run (`use_llm_quality: false`; quality scores are heuristic)

```bash
pip install -r requirements.txt
```

## Run

From `gneissweb/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs → dedup + Rule 5)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; the current runner still uses heuristic quality scores
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused on the current heuristic path

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, `dedup_min_tokens: 20`, keyword category / quality stand-ins). The paper distills ~10T tokens from FineWeb-V1.1.0 (15T) with sharded exact-substring dedup (length 50) and fastText quality + category filters. To approximate that **curation** path (not model training), do the following.

### 1. Prepare FineWeb-style documents

Replace `documents.jsonl` with extracted web documents (schema: `id`, `text`). Full FineWeb-V1.1.0 / GneissWeb dumps are not shipped here.

### 2. Align thresholds and dedup length

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL. YAML already mirrors Table 11 thresholds.

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| input | FineWeb-V1.1.0 ~15T tokens | 8 mock docs |
| `tau_dclm` / `tau_cosmo` | `0.002` / `0.03` | same |
| readability key / other | `< 70` / `< 30` | same |
| TokensPerChar key / other | `(0.10, 0.50)` / `(0.22, 0.28)` | same |
| `key_categories` | science, education, technology, medical | same ids |
| quality | DCLM-fastText + Cosmo fastText | heuristic `phi_dclm` / `phi_cosmo` |
| category | WatsonNLP / fastText | keyword heuristic |
| dedup | sharded suffix array, length 50 | first-`dedup_min_tokens` window (`20`) |

Set `dedup_min_tokens: 50` to match the paper length threshold. Quality and category remain heuristics unless you replace those scorers outside this package.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- FineWeb-15T download, sharding, and suffix-array exact-substring removal of repeated spans
- Training / running DCLM and Cosmo fastText quality classifiers and four category classifiers
- TokensPerByte annotations and the five ablation ensemble rules (this runner implements Rule 5 only)
- 1.4B ablation training and 11- / 20-benchmark evals
- GneissWeb 10T dataset hosting

Also known stand-ins vs the paper: `use_llm_quality`, `model`, `temperature`, `max_tokens`, and `reasoning` are loaded but the current `run.py` always uses the heuristic quality function; `--print-llm-io` does not change scoring.
