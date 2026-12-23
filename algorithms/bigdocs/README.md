# bigdocs

**Paper:** BigDocs: An Open Dataset for Training Multimodal Models on Document and Code Tasks  
**Authors:** Juan Rodriguez, Xiangru Jian, Siba Smarak Panigrahi, Tianyu Zhang, Aarash Feizi, Abhay Puri, Akshay Kalkunte, François Savard, Ahmed Masry, Shravan Nayak, Rabiul Awal, Mahsa Massoud, Amirhossein Abaskohi, Zichao Li, Suyuchen Wang, Pierre-André Noël, Mats Leon Richter, Saverio Vadacchino, Shubham Agarwal, Sanket Biswas, Sara Shanian, Ying Zhang, Noah Bolger, Kurt MacDonald, Simon Fauvel, Sathwik Tejaswi, Srinivas Sunkara, Joao Monteiro, Krishnamurthy DJ Dvijotham, Torsten Scholak, Nicolas Chapados, Sepideh Kharagani, Sean Hughes, M. Özsu, Siva Reddy, Marco Pedersoli, Yoshua Bengio, Christopher Pal, Issam Laradji, Spandana Gella, Perouz Taslakian, David Vazquez, Sai Rajeswar (ServiceNow / Mila and collaborators)  
**arXiv:** [https://arxiv.org/abs/2412.04626](https://arxiv.org/abs/2412.04626)  
**GitHub:** none (project page [https://bigdocs.github.io/](https://bigdocs.github.io/); datasets on Hugging Face; this project is built from the paper’s curation description)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **BigDocs** license filter and schema standardization. Given multimodal-style document rows, it keeps only allowed licenses with non-empty text and rewrites survivors to a fixed `bigdocs_v1` schema.

Stages:

1. **Load documents** — JSONL with `id`, `license`, `modality`, `text`, `image_ref`.
2. **License + empty-text filter** — keep a row only if `license` (lowercased) is in `allowed_licenses` **and** stripped `text` is non-empty. Rejects go to `filtered.jsonl` with `reason: license_or_empty`.
3. **Standardize** — emit `id`, `license`, `modality`, stripped `text`, `image_ref`, and `schema: bigdocs_v1` to `kept.jsonl`.

It does **not** download the 7.5M-pair corpus, run the BigDocs Toolkit / DataMaker handlers, OCR, NSFW / PII filters, or train document VLMs.

## Example walkthrough (one kept doc, one filtered doc)

Real `quick.yaml` smoke run (`run-20261223-053751`). No LLM.

### 1. Load inputs

```json
{
  "id": "b1",
  "license": "mit",
  "modality": "html",
  "text": "<h1>Title</h1><p>Hello</p>",
  "image_ref": "img1.png"
}
```

```json
{
  "id": "b2",
  "license": "proprietary",
  "modality": "pdf",
  "text": "Secret corp doc",
  "image_ref": "img2.png"
}
```

### 2–3. Filter + standardize

`b1` is kept (`mit` is allowed):

```json
{
  "id": "b1",
  "license": "mit",
  "modality": "html",
  "text": "<h1>Title</h1><p>Hello</p>",
  "image_ref": "img1.png",
  "schema": "bigdocs_v1"
}
```

`b2` is filtered:

```json
{
  "id": "b2",
  "license": "proprietary",
  "modality": "pdf",
  "text": "Secret corp doc",
  "image_ref": "img2.png",
  "reason": "license_or_empty"
}
```

On this fixture the run kept `b1`, `b3`, `b4` and filtered `b2`, `b5` (`run_summary.json`: `"docs": 5`, `"kept": 3`).

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `bigdocs/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture docs → license filter → bigdocs_v1 rows)
python3 run.py --config io_data/config/quick.yaml
```

`--print-llm-io` is accepted as a no-op (the pipeline makes no LLM calls).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock rows, three allowed license strings). The paper curates **BigDocs-7.5M** from 133 public vision-language datasets plus newly crawled sources, keeping about 20% after license filtering. To approximate that **curation** path (not model training or BigDocs-Bench evals), do the following.

### 1. Prepare a full candidate dump

Replace `documents.jsonl` with per-sample rows that carry a license string and text payload (schema: `id`, `license`, `modality`, `text`, `image_ref`). Full BigDocs-7.5M / source datasets are not shipped here.

### 2. Align license allow-list and scale I/O

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL.

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| sources | 133 public VL datasets + crawled data → 7.5M pairs | 5 mock rows |
| licenses kept | permissive (e.g. CC-BY, MIT, Apache 2, CC0) | `mit`, `apache-2.0`, `cc-by-4.0` |
| schema | unified metadata (license / origin / features) + DataMaker handlers | `bigdocs_v1` with five fields |
| images | real document images | `image_ref` string or null |

Add `cc0` (or other paper-permissive ids) to `allowed_licenses` if your dump uses those strings. Matching is case-insensitive exact string equality.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- BigDocs Toolkit handlers, bounding-box normalization, and contamination / NSFW / PII filters
- Full unified metadata (`image_license`, `annotation_license`, origin tracking, transformations)
- BigDocs-7.5M / BigDocs-Bench downloads and hosting
- Multimodal model training and document / code-generation evals

Also known stand-ins vs the paper: a single `license` field instead of separate image vs annotation licenses; `cc0` is not in the smoke allow-list.
