# silo

**Paper:** SILO Language Models: Isolating Legal Risk in a Nonparametric Datastore  
**Authors:** Sewon Min, Suchin Gururangan, Eric Wallace, Weijia Shi, Hannaneh Hajishirzi, Noah A. Smith, Luke Zettlemoyer (University of Washington / UC Berkeley / Allen Institute for AI)  
**arXiv:** [https://arxiv.org/abs/2308.04430](https://arxiv.org/abs/2308.04430)  
**GitHub:** [https://github.com/kernelmachine/silo-lm](https://github.com/kernelmachine/silo-lm)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **OPEN LICENSE CORPUS (OLC)** curation path. Given documents tagged with a license and domain, it keeps only allowed licenses, drops near-duplicates by word n-gram Jaccard, then writes surviving rows with a domain fraction and sample weight for rare-domain upsampling.

Stages:

1. **Load documents** — JSONL with `id`, `license`, `domain`, `text`.
2. **License filter** — keep a row only if `license` is in `allowed_licenses`. Rejects go to `filtered.jsonl` with `reason: license`. Matching is exact string equality (no lowercasing).
3. **Near-dup** — among licensed rows, drop a later document if its word `ngram_n` set has Jaccard ≥ `dedup_jaccard` against any earlier kept n-gram set. Rejects go to `filtered.jsonl` with `reason: dedup`.
4. **Domain reweight** — for each survivor, `domain_frac` is that domain’s share of kept docs; `sample_weight` is `upsample` when `domain_frac < rare_domain_threshold`, else `1.0`. Write `kept.jsonl` and `run_summary.json`.

The default `quick.yaml` run is LLM-free. It does **not** assemble the 228B-token OLC, train 1.3B LLaMA-style models, or build a kNN-LM / RIC-LM datastore.

## Example walkthrough (one kept doc, two filtered docs)

Real `quick.yaml` smoke run (`run-20261223-160154`). No LLM.

### 1. Load inputs

```json
{
  "id": "d1",
  "license": "public_domain",
  "domain": "law",
  "text": "The constitution establishes the framework of government and rights."
}
```

The fixture has six rows: `d1`–`d6`. `d5` repeats `d1`’s text. `d3` is tagged `copyrighted`.

### 2. License filter → `filtered.jsonl`

`allowed_licenses` is `[public_domain, permissive, attribution]`, so `d3` is dropped:

```json
{
  "id": "d3",
  "license": "copyrighted",
  "domain": "books",
  "text": "Once upon a time in a copyrighted novel chapter.",
  "reason": "license"
}
```

`d1`, `d2`, `d4`, `d5`, and `d6` pass (`licensed: 5`).

### 3. Near-dup → `filtered.jsonl`

With `ngram_n: 3` and `dedup_jaccard: 0.8`, `d5` matches `d1` (Jaccard `1.0`) and is dropped:

```json
{
  "id": "d5",
  "license": "public_domain",
  "domain": "law",
  "text": "The constitution establishes the framework of government and rights.",
  "reason": "dedup"
}
```

### 4. Domain reweight → `kept.jsonl`

Kept domains: `law` 1, `code` 2, `wiki` 1 (4 docs). Fractions are `0.25` / `0.5` / `0.25`. The keep test is `domain_frac < rare_domain_threshold` (`0.25`), so no fixture domain is rare and every `sample_weight` is `1.0`:

```json
{
  "id": "d1",
  "license": "public_domain",
  "domain": "law",
  "text": "The constitution establishes the framework of government and rights.",
  "domain_frac": 0.25,
  "sample_weight": 1.0
}
```

`run_summary.json`: `"docs": 6`, `"licensed": 5`, `"kept": 4`. If nothing is kept, the run exits with code 1.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `silo/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture docs → license filter → n-gram dedup → domain weights)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 mock docs, three allowed license strings, 3-gram Jaccard). The paper curates **OLC** (228B tokens) from 17 sources in three license buckets, then trains parametric SILO models. To approximate that **curation** path (not training or datastore inference), do the following.

### 1. Prepare a full candidate dump

Replace `documents.jsonl` with rows that already carry a license string, domain id, and text (schema: `id`, `license`, `domain`, `text`). Full OLC / Pile-domain dumps are not shipped here.

### 2. Align license allow-list and scale I/O

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| sources | 17 OLC sources → 228B tokens | 6 mock docs |
| license buckets | Public Domain, Permissive Software, Attribution (`pd` / `pdsw` / `pdswby`) | `public_domain`, `permissive`, `attribution` |
| dedup | document-level n-gram overlap within domains (and vs val/test) | global word 3-gram Jaccard `0.8` |
| rare-domain upsample | 3× for domains `< 5%` of tokens | `upsample: 2.0` when `domain_frac < 0.25` |

Set `rare_domain_threshold: 0.05` and `upsample: 3.0` if you want the paper’s rare-domain multipliers. This runner counts **documents**, not tokens.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Manual OLC source collection and license taxonomy at 228B tokens
- Parametric 1.3B LM training (60B / 250B / 350B token budgets)
- Nonparametric datastores (kNN-LM, RIC-LM) and inference-time interpolation
- 14-domain perplexity and zero-shot classification evals
- MIMIC-III PII filtering used in the paper’s medical eval

Also known stand-ins vs the paper: exact license-string allow-list; document-count domain fractions instead of token-share; global Jaccard instead of per-domain n-gram overlap; `sample_weight` written as metadata rather than applied as actual upsampling of the JSONL.
