# typed_position_unitization

**Paper:** Decomposing Unitization and Typing for Efficient and Consistent Span-Bound Concept Annotation  
**Authors:** Nupoor Gandhi, Michael Bada, Emma Strubell (Carnegie Mellon University / University of Chicago)  
**Venue:** ACL 2026 (Findings)  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **typed-position unitization** path. Given gold spans, mass typed positions, and an unlabeled remainder, it drops discontinuous / extra empty gold rows, inserts a `♦` marker, infers span boundaries with an LLM, merges gold and gold-like annotations, and writes a tiny silver NER set.

Stages:

1. **Load and preprocess** — drop discontinuous spans; keep at most `negative_keep` gold sentences with no remaining spans.
2. **Typed-position augmentation** — for each gold span, insert `♦` at a seeded random character inside the span.
3. **Mass typed positions** — insert `♦` at the provided character index on `split: mass` rows.
4. **Span inference** — prompt `prompts/unitize.md` with one gold exemplar; keep an inferred span only if it covers the marker, then expand to token boundaries.
5. **Merge** — write gold documents plus gold-like documents assembled from inferred mass spans.
6. **Silver remainder** — prompt `prompts/ner.md` on `split: unlabeled` rows, keep GENIA-style types whose surface form occurs in the sentence, and concatenate with the merged set as `final.jsonl`.

It does **not** fine-tune a boundary model or a final NER model.

## Example walkthrough (one gold sentence and one mass sentence)

Real `quick.yaml` smoke run (`run-20261224-180443`). Marker offsets and inferred spans can vary with `seed` and the LLM.

### 1. Load inputs

The fixture has 8 GENIA-style sentences. `g3` dropped one discontinuous `Expression` span. `g4` was kept as the single empty gold negative; `g5` was dropped because `negative_keep` is 1.

```json
{
  "id": "g1",
  "split": "gold",
  "text": "The NF-kappa B protein binds the interleukin-2 promoter in activated T cells.",
  "spans": [
    {"start": 4, "end": 14, "type": "protein", "text": "NF-kappa B"}
  ]
}
```

### 2–3. Markers → `typed_positions.jsonl` / `mass_positions.jsonl`

Gold span `NF-kappa B` received a random interior marker:

```json
{
  "id": "g1-p0",
  "doc_id": "g1",
  "marked_text": "The NF-ka♦ppa B protein binds the interleukin-2 promoter in activated T cells.",
  "marker_index": 9,
  "type": "protein",
  "gold_text": "NF-kappa B"
}
```

Mass row `m1` marked `STAT1` at character 33 and `macrophages` at character 50.

### 4–6. Infer, merge, silver → `final.jsonl`

All four mass positions were kept. For `m1-p1` the model returned `macro`, and token expansion recovered `macrophages`. The unlabeled sentence `u1` received silver spans `Tumor necrosis factor alpha` / `protein` and `hepatocytes` / `cell type`.

`run_summary.json`: `"loaded": 7`, `"typed_positions": 7`, `"inferred": 4`, `"merged": 6`, `"silver": 1`, `"final": 7`.

```json
{
  "id": "m1",
  "text": "Interferon gamma activated the STAT1 protein in macrophages.",
  "spans": [
    {"start": 31, "end": 36, "type": "protein", "text": "STAT1"},
    {"start": 48, "end": 59, "type": "cell type", "text": "macrophages"}
  ],
  "source": "gold_like"
}
```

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

From `typed_position_unitization/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (gold / mass / unlabeled fixture sentences → markers → inferred spans → merged + silver)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If no mass span is inferred, or `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 GENIA-style sentences, flash chat unitizer / NER). The paper uses 100–200 gold sentences, mass typed-position annotation, and fine-tuned Llama / Qwen / Mistral boundary models on CRAFT, GENIA, and POLIANNA. To approximate that **annotation** path (not model training), do the following.

### 1. Prepare gold, mass, and unlabeled rows

Replace `corpus.jsonl` with sentence rows. Gold rows need `spans` (`start`, `end`, `type`, `text`). Mass rows need `positions` (`index`, `type`). Unlabeled rows use `split: unlabeled`. Full CRAFT / GENIA / POLIANNA dumps are not shipped here.

### 2. Raise annotation knobs

Create a new YAML (copy `quick.yaml`) and point `corpus` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| gold seed | 100 CRAFT / 200 GENIA & POLIANNA sentences | 5 gold fixture sentences |
| boundary model | fine-tuned 1B–10B instruct models | one-shot `qwen/qwen3.5-flash-02-23` with a single gold exemplar |
| mass annotation | remaining budget as typed positions | 2 fixture sentences |
| remainder | silver NER from the final concept model | one unlabeled sentence, prompted NER |
| marker | `♦` at a random gold-span character | same marker, seeded RNG |

Point `model` at a strong OpenAI-compatible endpoint. For paper fidelity, train a span-boundary model on the gold typed positions instead of prompting a chat model.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Human typed-position annotation collection
- LoRA fine-tuning of the boundary model `A_p2s` and the final concept model `A_f`
- Strict / relaxed F1, boundary accuracy, and inter-annotator agreement studies

Also known stand-ins vs the paper: in-context LLM unitization instead of a trained boundary model; token expansion after a possibly truncated span string; silver NER by prompting rather than a trained `A_f`.
