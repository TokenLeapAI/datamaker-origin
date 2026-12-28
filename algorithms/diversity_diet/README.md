# diversity_diet

**Paper:** A Diversity Diet for a Healthier Model: A Case Study of French ModernBERT  
**Authors:** Louis Estève, Christophe Servan, Thomas Lavergne, Agata Savary (Université Paris-Saclay / CNRS / LISN; AMIAD)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2602.22014](https://arxiv.org/abs/2602.22014)  
**Code:** [https://gitlab.lisn.upsaclay.fr/esteve/transformers](https://gitlab.lisn.upsaclay.fr/esteve/transformers)

## Pipeline description

This project implements the paper’s **diversity-diet sampling** recipe for pretraining text. Given a shuffled sentence pool, it normalizes surface noise, splits a shared BASE from an EXTENSION pool, grows a high-entropy DIVERSE set with Algorithm 1 (patient add-only), and writes a same-size RANDOM control plus Lee and gradient-descent comparison samples.

Stages:

1. **Load and shuffle** — read `sentences.jsonl` and shuffle with `seed`.
2. **Normalize** — replace URLs, HTML tags, paths, phones/numbers, emoticons, repeated punctuation, alphanumeric runs, and non-French characters with placeholders.
3. **BASE / EXTENSION split** — first `base_size` shuffled rows are BASE; the rest are EXTENSION.
4. **Patient add-only sampling** — Algorithm 1: scan EXTENSION, keep sentences that raise Shannon entropy, and commit the best candidate after `exhaustivities` beneficial hits, until `max_size`.
5. **Comparison samplers** — Lee et al. add/replace/remove search and a sigmoid membership gradient-descent sampler over the full shuffled pool.
6. **Random control and export** — add a random EXTENSION slice to BASE, score entropies, and write the DIVERSE rows to `final.jsonl`.

It does **not** download French Wikipedia / OPUS, pre-train ModernBERT, or run downstream fine-tuning.

## Example walkthrough (one smoke run)

Below is the real path from `quick.yaml` (`run-20261224-173616`). Sampling is deterministic for a fixed `seed`.

### 1–2. Load, shuffle, normalize

The fixture has 16 French sentences. After shuffle, `s04` is first. Normalization replaces the hour with a placeholder:

```json
{
  "id": "s04",
  "text": "La boulangerie ouvre à 7 heures le dimanche.",
  "source": "opus",
  "normalized": "La boulangerie ouvre à [NUMBER] heures le dimanche."
}
```

`s05` becomes `Contactez le service au [NUMBER] ou sur [URL]`. `s13` replaces the emoticon with `[EMOTICON]`.

### 3–4. Split and Algorithm 1 → `diverse.jsonl`

BASE is `s04`, `s15`, `s08`, `s10`. EXTENSION has the other 12 ids. With `exhaustivities: [3, 2, 1]` and `max_size: 8`, Algorithm 1 added:

| Added id | Entropy | Size |
| --- | --- | --- |
| `s14` | 5.1121 | 5 |
| `s13` | 5.3683 | 6 |
| `s16` | 5.5750 | 7 |
| `s11` | 5.6940 | 8 |

### 5–6. Controls → `final.jsonl`

`run_summary.json`: `"sentences": 16`, `"diverse": 8`, `"random": 8`, `"entropy_diverse": 5.694`, `"entropy_random": 5.393`. One kept DIVERSE row:

```json
{
  "id": "s14",
  "text": "Le laboratoire mesure la salinité de l'estuaire chaque matin.",
  "normalized": "Le laboratoire mesure la salinité de l'estuaire chaque matin.",
  "split": "extension",
  "entropy": 5.694026911074394
}
```

## Prerequisites

- Python 3.10+

```bash
pip install -r requirements.txt
```

This pipeline makes no LLM calls. `--print-llm-io` is accepted and only logs that fact.

## Run

From `diversity_diet/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (16 fixture sentences → BASE 4 → DIVERSE 8 + random control)
python3 run.py --config io_data/config/quick.yaml
```

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (16 mock sentences, BASE 4, target size 8). The paper samples French Wikipedia + OPUS (about 2.4B words) and pre-trains ModernBERT. To approximate that **sampling** path (not model training), do the following.

### 1. Prepare the FULL sentence pool

Replace `sentences.jsonl` with shuffled French Wikipedia / OPUS sentences (`id`, `text`, optional `source`). Full dumps are not shipped here.

### 2. Raise sampling knobs

Create a new YAML (copy `quick.yaml`) and point `sentences` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| FULL | French Wikipedia + OPUS, ~2.4B words | 16 mock sentences |
| BASE | ~5% of FULL | `base_size: 4` |
| `max_size` (`S`) | 150M / 230M / 400M word targets | `8` |
| `exhaustivities` (`E`) | e.g. 170→20, 16→4, or only 1 | `[3, 2, 1]` |
| Lee / GD | comparison samplers | same algorithms on the tiny pool |

Raise `base_size` and `max_size` to paper-scale fractions of FULL. Keep Algorithm 1 as the primary DIVERSE sampler.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- ModernBERT pre-training and the 483-hour H100 compute budget
- Downstream French benchmarks (PAWS-X, XNLI, MASSIVE, WikiNER, MultiATIS++, MEDIA)
- Full Wikipedia / OPUS downloads

Also known stand-ins vs the paper: a 16-sentence French fixture; whitespace/regex normalization instead of the paper’s full preprocessing stack; Lee and gradient-descent samplers are comparison artifacts, not the exported `final.jsonl` corpus.
