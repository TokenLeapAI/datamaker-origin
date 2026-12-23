# medvl_synther

**Paper:** Synthesizing High-Quality Visual Question Answering from Medical Documents with Generator-Verifier LMMs  
**Authors:** Xiaoke Huang, Ningsen Wang, Hui Liu, Xianfeng Tang, Yuyin Zhou (UC Santa Cruz, Amazon Research, Fudan University)  
**arXiv:** [https://arxiv.org/abs/2510.25867](https://arxiv.org/abs/2510.25867)  
**GitHub:** [https://github.com/UCSC-VLAA/MedVLSynther](https://github.com/UCSC-VLAA/MedVLSynther) (data-pipeline portions only: `synthesis/`)

## Pipeline description

This project implements the paper’s **MedVLSynther** medical VQA data-curation / synthesis recipe. Given Biomedica-style figure records (caption + in-text context + modality labels, optional local images), it pre-filters by allowed clinical / microscopy labels, generates a 5-option MCQ with a rubric-guided multimodal LLM, verifies with a multi-stage rubric LMM, annotates `verify_pass` / normalized `verify_score`, filters by score threshold (+ essential gates), rebalances answer letters A–E, lightly decontaminates against mock eval stems, and emits MedSynVQA-style JSONL plus a completion-format JSONL.

Stages:

1. **Load + label pre-filter** — figures (`id`, `caption`, `context`, `image_paths`, primary/secondary labels) and eval stems; keep Clinical Imaging secondaries + Microscopy/`light microscopy`.
2. **Rubric-guided generation** — multimodal LLM produces a self-contained 5-option MCQ `{question, options{A..E}, answer}`.
3. **Multi-stage verification** — verifier LMM returns a rubric list (essential / important / optional / pitfall).
4. **Annotate scores** — compute `verify_pass` (essentials full weight) and normalized `verify_score`.
5. **Filter by threshold** — keep items with `verify_score ≥ τ` and (optionally) `verify_pass`.
6. **Rebalance answer letters** — remap options toward uniform A–E.
7. **Light decontamination** — drop stems overlapping mock eval questions (normalized-overlap stand-in).
8. **Emit** — write `medsyn_vqa.jsonl` and `completion.jsonl`.

It does **not** download Biomedica, run local vLLM generators, fine-tune LMMs, package parquet/HF Image features, or run medical VQA benchmarks.

## Example walkthrough (one source figure)

Below is one real path from `quick.yaml` for figure `fig_ct_002`, through stages 1–8. Intermediate fields like `model` / `generated_at` are omitted for brevity. The diagram row `fig_graph_003` is dropped by the label filter; `fig_mri_001` was synthesized but failed the essential+score gate in this run.

### 1. Load + label pre-filter

```json
{
  "id": "fig_ct_002",
  "caption": ["Axial contrast-enhanced CT of the abdomen demonstrating a hypodense lesion in the right hepatic lobe."],
  "context": [["Follow-up imaging after chemotherapy. The hepatic lesion measures approximately 2.1 cm and remains well circumscribed."]],
  "image_paths": ["images/sample_ct.png"],
  "image_primary_label": ["Clinical Imaging"],
  "image_secondary_label": ["computerized tomography"]
}
```

Label filter keeps Clinical Imaging + allowed secondaries (and Microscopy/`light microscopy`); the fixture’s Diagram row is dropped.

### 2. Rubric-guided generation → MCQ

```json
{
  "question": "A patient undergoes follow-up abdominal imaging after chemotherapy. The axial contrast-enhanced CT scan reveals a well-circumscribed, hypodense lesion in the right hepatic lobe measuring approximately 2.1 cm. Which of the following best describes the radiological appearance of this finding?",
  "options": {
    "A": "Hyperdense mass with irregular margins",
    "B": "Hypodense lesion with well-defined borders",
    "C": "Isointense nodule with heterogeneous enhancement",
    "D": "Diffuse low-attenuation area without clear demarcation",
    "E": "Calcified focus with central necrosis"
  },
  "answer": "B"
}
```

### 3–4. Verify + annotate

Verifier returns a rubric list; essentials must be full weight for `verify_pass`. Example annotation:

```json
{
  "verify_pass": true,
  "verify_score": 0.7884615384615384
}
```

### 5–6. Filter + rebalance

With `min_score: 0.50` and `require_pass: true`, this item is kept. Rebalance remaps letters toward uniform A–E (on a 1-row emit the mapping may still change option order). Example after remap in the recorded run (`answer` → `A` while option text for the correct choice stays “Hypodense lesion with well-defined borders”):

```json
{
  "id": "fig_ct_002",
  "question": "A patient undergoes follow-up abdominal imaging after chemotherapy. The axial contrast-enhanced CT scan reveals a well-circumscribed, hypodense lesion in the right hepatic lobe measuring approximately 2.1 cm. Which of the following best describes the radiological appearance of this finding?",
  "options": {
    "A": "Hypodense lesion with well-defined borders",
    "B": "Hyperdense mass with irregular margins",
    "C": "Isointense nodule with heterogeneous enhancement",
    "D": "Diffuse low-attenuation area without clear demarcation",
    "E": "Calcified focus with central necrosis"
  },
  "answer": "A",
  "image_paths": ["images/sample_ct.png"],
  "caption": ["Axial contrast-enhanced CT of the abdomen demonstrating a hypodense lesion in the right hepatic lobe."],
  "context": [["Follow-up imaging after chemotherapy. The hepatic lesion measures approximately 2.1 cm and remains well circumscribed."]],
  "verify_pass": true,
  "verify_score": 0.7884615384615384
}
```

### 7–8. Decontam + emit → `medsyn_vqa.jsonl` / `completion.jsonl`

No eval-stem overlap for this item. Completion row:

```json
{
  "prompt": "Image(s): ['images/sample_ct.png']\nCaption: ['Axial contrast-enhanced CT of the abdomen demonstrating a hypodense lesion in the right hepatic lobe.']\nQuestion: A patient undergoes follow-up abdominal imaging after chemotherapy. ...\nOptions: {...}",
  "completion": "A"
}
```

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)
- Prefer a **vision-language** model id when `ignore_image: false` and image files are present

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `medvl_synther/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture figures → ≤2 after label filter)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, rubric, ...)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `medsyn_vqa.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing `id`s in the **current** run dir’s `medsyn_vqa.jsonl` are skipped (fresh run dir each invocation).

Image binaries are not shipped under `io_data/input_data/`. Missing paths are skipped at attach time; for caption/context-only smoke tests set `ignore_image: true` in the YAML. For multimodal runs, place files at the `image_paths` listed in `figures.jsonl` (or absolute paths).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 figure rows, `max_samples: 2`, `min_score: 0.50`, flash VLM). The paper’s curation pipeline scales open biomedical figures to MedSynVQA (~**13k** audited questions / ~**15k** images) with strong generator/verifier VLMs and τ=**0.9670**. To approximate that **data-generation / curation** pipeline (not LMM SFT/RL or benchmark eval), do the following.

### 1. Prepare full Biomedica-style figures

Convert curated figure groups to the seed JSONL schema (`id`, `caption`, `context`, `image_paths`, `image_primary_label`, `image_secondary_label`) and place corresponding image files where `image_paths` resolve. Upstream starts from Biomedica / PMC-OA webdatasets; this repo only ships a 3-row fixture under `io_data/input_data/`.

### 2. Raise filter and quality gates

Create a new YAML (copy `quick.yaml`) and point `figures` / `eval_stems` / outputs at full paths. Paper settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| Corpus | PMC / Biomedica → ~13k MedSynVQA | 3 fixture rows / `max_samples: 2` |
| Generator | GLM-4.5V-108B | `qwen/qwen3.5-flash-02-23` |
| Verifier | Qwen2.5-VL-72B | same default `model` |
| `min_score` (τ) | `0.9670` | `0.50` |
| `require_pass` | `true` | already `true` |
| `ignore_image` | `false` (multimodal) | `false` (images optional locally) |
| `generate_max_tokens` / `verify_max_tokens` | large local | `1024` / `2048` |
| `workers` | multi-GPU / multi-process | `1` |
| Decontam | MinHash / FAISS / image-hash | normalized stem overlap |

Raise `max_samples`, restore `min_score: 0.9670`, and point `model` at strong VLMs. Prefer separate generator vs verifier model ids (upstream does); this code uses a single `model` key—swap between stages / resume if needed.

### 3. Use paper-scale eval stems for decontamination

Replace `eval_stems.jsonl` with stems from the target medical VQA eval suites. The repo’s overlap check is a **normalized string stand-in**; for fidelity, replace `lib/decontam.py` with upstream MinHash / Levenshtein / FAISS / image-hash contamination.

### 4. Prefer strong multimodal endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible VLM with enough concurrency via `workers`. Keep `ignore_image: false` and ensure image paths exist.

### 5. What this repo still does not cover

Even after the steps above, the following paper / upstream pieces are **out of scope** here and must be done elsewhere:

- Biomedica / HuggingFace full corpus download and tar parsing at scale
- Parquet / HF Image bytes packaging (`convert_json_parquet_mp.py`, `construct_trainset*`)
- Attribute tagging LMMs and CoT SFT paths
- Model training / SFT / RLVR (GRPO) / experiments / medical VQA eval harnesses
- Full MinHash / FAISS / image-hash contamination suites
- Same-caption multi-image grouping at Biomedica scale

Also known stand-ins vs the paper: flash VLM + lowered τ on the smoke fixture; normalized stem decontam instead of the full contamination suite; JSONL emit instead of parquet trainsets.
