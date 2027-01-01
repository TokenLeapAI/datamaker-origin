# deid_synth

**Paper:** Data-Constrained Synthesis of Training Data for De-Identification  
**Authors:** Thomas Vakili, Aron Henriksson, Hercules Dalianis (Stockholm University)  
**Venue:** ACL 2025

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s data-constrained synthetic clinical NER corpus path. Given a tiny **fictional** gold set, it takes 3-word seeds from validation notes, synthesizes new notes from a train-style hint, filters short outputs, chunks long notes, annotates PII with a train gazetteer plus an LLM, and writes privacy statistics.

Stages:

1. **Load gold** — `gold.jsonl` with fictional notes and gold entities. Splits are `train`, `val`, and `test`.
2. **Seeds** — for each `val` row, keep the first three whitespace tokens as `seed`.
3. **Synthesize** — prompt `prompts/generate.txt` with `samples_per_seed` (sample `1`). The style hint is the first `train` note. If the model output does not start with the seed, prepend the seed.
4. **Length filter** — keep a synthetic note when it has at least `min_tokens` whitespace tokens (sample `10`).
5. **Chunk** — split notes longer than `chunk_words` (sample `128`) into word chunks.
6. **Annotate** — build a gazetteer from `train` gold entities, match those strings in each chunk, then prompt `prompts/annotate.txt`. LLM spans are kept only for labels `PERSON`, `DATE`, `LOCATION`, `PHONE`, and `ID`, and only if the span occurs in the text. Gazetteer spans win on overlap.
7. **Privacy stats and export** — compute lexical diversity, 3-gram and 5-gram recall against all gold notes, and entity counts. Write annotated chunks to `final.jsonl`.

It does **not** load real PHI, domain-adapt a local LM, fine-tune a gold NER model, or train a downstream de-identification model. All fixture names, phones, and record ids are invented.

## Example walkthrough (seed `g3`)

Real `quick.yaml` smoke run (`run-20261224-142525`). Synthetic notes and entity spans can vary across runs.

### 1–2. Load gold and build seeds

The fixture has five fictional notes. Validation rows `g3` and `g4` produced seeds `Elena Voss presented` and `Omar Kedric was`.

```json
{
  "id": "g3",
  "split": "val",
  "text": "Elena Voss presented to Cedar Street Clinic on 2 January 2024 with migraine. Phone 555-0177. Record ID CS-22018."
}
```

### 3–5. Synthesize, filter, chunk

Both synthetic notes passed `min_tokens: 10` and stayed under 128 words, so each became one chunk.

### 6–7. Annotate and export → `final.jsonl`

One annotated chunk from seed `g3`:

```json
{
  "id": "s1_c0",
  "parent_id": "s1",
  "seed": "Elena Voss presented",
  "text": "Elena Voss presented to the St. Jude Outpatient Center on 14 November 2023 ...",
  "entities": [
    {"label": "PERSON", "text": "Elena Voss", "start": 0, "end": 10, "source": "llm"},
    {"label": "LOCATION", "text": "St. Jude Outpatient Center", "start": 28, "end": 54, "source": "llm"}
  ]
}
```

The companion `g4` note reused train strings from the `g1` style hint, including `Harborview Clinic` and `HV-10021`; the gazetteer tagged those spans. `g5` (`test`) is loaded and unused.

`run_summary.json`: `"gold": 5`, `"seeds": 2`, `"synth_raw": 2`, `"filtered": 2`, `"final": 2`. Privacy on this run: lexical diversity `≈ 0.746`, 3-gram recall `≈ 0.077`, 5-gram recall `≈ 0.015`.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

Use only fictional or properly authorized notes. The shipped fixture is invented.

## Run

From `deid_synth/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 val seeds → synthetic notes → gazetteer + LLM NER)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 fictional notes, 1 sample per val seed, flash chat generator / annotator). The paper domain-adapts clinical LMs and generates 80 samples per validation seed. To approximate that **synthetic NER corpus** path (not downstream NER training), do the following.

### 1. Prepare a gold NER split

Replace `gold.jsonl` with authorized notes (`id`, `split`, `text`, `entities`). Keep real clinical PHI out of this repo unless you have a lawful, access-controlled workflow. The paper uses SEPR PHI and MEDDOCAN.

### 2. Raise synthesis knobs

Create a new YAML (copy `quick.yaml`) and point `gold` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| gold | SEPR / MEDDOCAN splits | 5 fictional notes |
| seeds | 3-word prefixes from validation | same rule |
| samples per seed | 80 | `1` |
| generator | domain-adapted GPT-SW3 / FLOR | `qwen/qwen3.5-flash-02-23` |
| annotator | fine-tuned gold NER model | train gazetteer + LLM spans |
| chunking | paper preprocessing | `chunk_words: 128` |

Raise `samples_per_seed`. Point `model` at a stronger generator. Keep outputs fictional unless the source corpus is authorized.

### 3. Prefer a trained NER annotator

This stand-in never trains SweDeClin-BERT or a Spanish NER model.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Real clinical corpus access
- QLoRA domain adaptation
- Gold NER model training
- Downstream synthetic-NER training and gold test evaluation

Also known stand-ins vs the paper: fictional fixture; prompted generation instead of a domain-adapted LM; gazetteer + LLM annotation instead of a fine-tuned NER model.
