# annohid

**Paper:** AnnoHID: LLM-Assisted Annotation Framework for Low-Resource Medical Texts  
**Authors:** Annisa Maulida Ningtyas, Guntur Budi Herwanto, Yunita Sari, Rifki Afina Putri, Filip Kovacevic, Alaa El-Ebshihy, Varvara Arzt, Florina Piroi (Universitas Gadjah Mada / TU Wien)  
**Venue:** ACL 2026 (System Demonstrations)  
**GitHub:** [https://github.com/gunturbudi/annohid](https://github.com/gunturbudi/annohid)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **AnnoHID** annotation path. Given low-resource medical posts, it LLM-preannotates overlapping NER spans, verifies those spans against the source text, runs an LLM review stand-in, maps SYMPTOM / DISEASE / MEDICATION / PROCEDURE entities through a three-step concept-normalization prompt, looks up SNOMED-CT candidates, and keeps or revises the top hit with an MCN review stand-in.

Stages:

1. **Load** — `documents.jsonl`; snapshot to `loaded.jsonl`.
2. **NER pre-annotation** — prompt `prompts/ner.md`. Parse entity JSON with types `SYMPTOM`, `DISEASE`, `BODY_PART`, `MEDICATION`, and `PROCEDURE` → `ner_raw.jsonl`.
3. **Span verification** — `lib/ner.py` relocates each span in the source text and drops unknown types or missing spans → `ner_verified.jsonl`.
4. **NER review stand-in** — prompt `prompts/review.md`. Re-verify accepted spans and merge confidence / reasoning from the prior pass → `ner_reviewed.jsonl`.
5. **Three-step MCN** — for MCN types only, prompt `prompts/mcn.md` to translate the span to English, normalize to a formal term, and emit a search term → `mcn_raw.jsonl`. `BODY_PART` is skipped.
6. **SNOMED mapping** — `lib/snomed.py` queries live SNOMED endpoints when available, otherwise a local fallback dictionary → `snomed_mapped.jsonl`.
7. **MCN review stand-in** — prompt `prompts/mcn_review.md`. Accept a chosen id only if it is among the candidates; otherwise keep the top hit or mark the span unmapped → `final.jsonl`.

It does **not** run the Django annotation UI, assign annotators, or reproduce the 21-person user study.

## Example walkthrough (one diabetes post)

Real `quick.yaml` smoke run (`run-20261223-225504`). NER, review, and SNOMED hits can vary across runs.

### 1. Load inputs

```json
{
  "id": "indo-dm-1",
  "source": "alodokter-fixture",
  "text": "Sudah 2 minggu saya sering haus dan sering buang air kecil. Gula darah tinggi, dokter bilang diabetes. Sekarang minum metformin 500mg dua kali sehari."
}
```

The fixture has three Bahasa Indonesia posts: diabetes, tuberculosis-like symptoms, and suspected stroke.

### 2–4. NER, verify, review

`indo-dm-1` produced six raw spans. LLM offsets were slightly off (`haus` at 30–34); verification relocated them (`haus` at 27–31). `ner_dropped.jsonl` is empty. The review stand-in accepted the same six spans.

### 5–7. MCN, SNOMED, review → `final.jsonl`

All mapped SNOMED hits used the local fallback. `2 minggu` stayed unmapped. `haus` mapped to Polydipsia (`17173007`).

```json
{
  "id": "indo-dm-1",
  "entities": [
    {"text": "haus", "entity_type": "SYMPTOM", "formal": "Polydipsia", "snomed_id": "17173007", "snomed_source": "fallback", "mcn_review": "accept"}
  ]
}
```

The tuberculosis post kept overlapping `Batuk berdahak` / `Batuk` and `rontgen dada` / `rontgen` spans; the review marked the atomic duplicates `reject` while keeping the compound spans. `run_summary.json`: `"loaded": 3`, `"final": 3`, `"entities": 20`.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

SNOMED lookup tries public NHS / Snowstorm endpoints and falls back to the local dictionary if those calls fail.

## Run

From `annohid/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture posts → NER → review stand-in → MCN → SNOMED → MCN review)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If every document has an empty entity list, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock Bahasa Indonesia posts, flash chat NER / MCN, local SNOMED fallback). The paper uses Gemini-2.5 Flash with LangExtract on Alodokter posts, human review in a web UI, and live SNOMED-CT lookup. To approximate that **pre-annotation** path (not the user study or production UI), do the following.

### 1. Prepare medical posts

Replace `documents.jsonl` with post rows (`id`, `text`, optional `source`). Full Alodokter dumps are not shipped here. Official code is at [gunturbudi/annohid](https://github.com/gunturbudi/annohid).

### 2. Raise corpus size

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | Alodokter medical Q&A | 3 mock posts |
| NER / MCN model | Gemini-2.5 Flash + LangExtract | `qwen/qwen3.5-flash-02-23` |
| review | human annotator | LLM review stand-in |
| SNOMED | live SNOMED-CT API | live lookup with local fallback |
| language | Bahasa Indonesia | same fixture language |

Point `model` at a strong medical-capable endpoint. Keep live SNOMED access if you need paper-like concept ids rather than the fallback table.

### 3. Prefer human review

The NER and MCN review stages are LLM stand-ins. Paper AnnoHID is human-in-the-loop: annotators accept, reject, or revise suggested spans and concept links.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Django admin / annotator UI and assignment workflow
- 21-annotator agreement study (`κ` for NER and MCN)
- Time-on-task measurements and pre-annotation bias analysis
- Production hosting of the AnnoHID demo

Also known stand-ins vs the paper: flash chat instead of Gemini-2.5 Flash; LLM review instead of human annotators; fixture posts instead of Alodokter dumps; SNOMED fallback when live lookup fails.
