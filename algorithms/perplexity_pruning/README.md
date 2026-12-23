# perplexity_pruning

**Paper:** Perplexed by Perplexity: Perplexity-Based Data Pruning With Small Reference Models  
**Authors:** Zachary Ankner, Cody Blakeney, Kartik Sreenivasan, Max Marion, Matthew L. Leavitt, Mansheej Paul  
**arXiv:** [https://arxiv.org/abs/2405.20541](https://arxiv.org/abs/2405.20541)  
**GitHub:** none (paper states code would be released later; this project is built from the paper)

## Pipeline description

This project implements a **unigram stand-in** for small-reference perplexity pruning. Given a document pool, it splits off a reference subset, fits a unigram LM on that subset, scores the remaining train split by perplexity, and keeps a low / medium / high band at `selection_rate`.

Stages:

1. **Load** — read `documents.jsonl` (`id`, `text`) and snapshot `loaded.jsonl`.
2. **Ref / train split** — sample `ref_fraction` of ids (at least 1, and not the whole pool when `n > 1`) into `d_ref`; the rest is `d_train`.
3. **Fit reference unigram** — token counts on `d_ref` become log-priors with an unknown-token floor.
4. **Score** — compute unigram perplexity of each `d_train` doc.
5. **Band select** — keep `max(1, int(n_train * selection_rate))` docs by `criterion`: `low` (lowest ppl), `high` (highest ppl), or `medium` (window around the median).

It does **not** train a 125M MPT reference model, tokenize with the GPT-4 tokenizer, or train 1B / 3B final models on The Pile or Dolma.

## Example walkthrough (one train doc)

Below is the real `quick.yaml` path. Reference split on this fixture: `d1`, `d2`. Train split: `d3`–`d8`. With a two-doc unigram, every train doc hit the same capped perplexity, so `criterion: low` kept the first three train rows in file order.

### 1. Load inputs

```json
{"id": "d3", "text": "Perplexity measures how well a language model predicts a sample; lower values indicate better fit."}
```

### 2. Split → `d_ref.jsonl` / `d_train.jsonl`

```json
{"id": "d1", "text": "Neural networks learn hierarchical representations from large unlabeled text corpora during pre-training."}
```

```json
{"id": "d3", "text": "Perplexity measures how well a language model predicts a sample; lower values indicate better fit."}
```

### 3–4. Unigram perplexity → `scores.jsonl`

```json
{"id": "d3", "ppl": 19.999999999999996}
```

`d4`–`d8` received the same `ppl` on this smoke run.

### 5. Low band → `kept.jsonl`

`selection_rate: 0.5` on 6 train docs keeps 3. Ties preserve train order, so `d3`, `d4`, and `d5` were kept:

```json
{
  "id": "d3",
  "text": "Perplexity measures how well a language model predicts a sample; lower values indicate better fit.",
  "ppl": 19.999999999999996,
  "decision": "keep"
}
```

## Prerequisites

- Python 3.10+
- No LLM API key (pipeline is LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `perplexity_pruning/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs → 2 ref / 6 train → low-ppl keep at 50%)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, `ref_fraction: 0.25`, `criterion: low`, unigram reference). The paper trains a 125M reference LM on a data split and prunes The Pile / Dolma at selection rate 50%. To approximate that **pruning** pipeline (not model training), do the following.

### 1. Prepare a large pretraining pool

Replace `documents.jsonl` with the target corpus (`id`, `text`). Keep enough documents that the reference split can support a real LM (the paper trains the reference on a dedicated split for 26B tokens).

### 2. Raise pruning knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | The Pile / Dolma | 8 mock docs |
| reference | 125M MPT trained on the ref split | unigram LM on 2 fixture docs |
| `selection_rate` | 0.5 in the main tables | `0.5` |
| `criterion` | best: `high` on Pile, `medium` on Dolma; `low` also evaluated | `low` |
| `ref_fraction` | dedicated reference split | `0.25` |

Set `criterion` to the band that matches the corpus mix you care about. A larger `ref_fraction` is needed before unigram scores stop collapsing on tiny fixtures.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training the 125M reference transformer
- GPT-4 tokenization and next-token perplexity
- Training 1B / 3B final models, over-training, and data-constrained repeats
- Downstream MMLU / HellaSwag evals

Also known stand-ins vs the paper: whitespace unigram perplexity instead of a neural LM; count-based `int(n * rate)` bands instead of empirical CDF percentiles.
