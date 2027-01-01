# meta_rater

**Paper:** Meta-rater: A Multi-dimensional Data Selection Method for Pre-training Language Models  
**Authors:** Xinlin Zhuang, Jiahui Peng, Ren Ma, Yinfan Wang, Tianyi Bai, Xingjian Wei, Jiantao Qiu, Chi Zhang, Ying Qian, Conghui He (Shanghai AI Laboratory / East China Normal University)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/opendatalab/Meta-rater](https://github.com/opendatalab/Meta-rater)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s multi-dimensional pretraining data selection path. Given a document pool, it scores each row on PRRC and other quality features, samples Dirichlet weight vectors, estimates a proxy loss for each vector, fits a ridge regressor from weights to proxy loss, searches for low-loss weights, and keeps the top documents under those weights.

Stages:

1. **Load inputs** — `docs.jsonl` (`id`, `content`).
2. **Quality scoring** — compute 16 rule features from `content`, then prompt five LLM raters: `professionalism`, `readability`, `reasoning` (`prompts/reason.txt`), `cleanliness`, and `fineweb_edu`. Unparsed LLM scores default to `2.5`. All 21 features are min-max normalized onto `[0, 5]`.
3. **Dirichlet weights** — sample `n_weights` random weight vectors over the 21 features.
4. **Proxy subset selection** — for each weight vector, keep the top `keep_ratio` of documents by weighted score (`ceil(n * keep_ratio)`, at least 1). Proxy loss is `5 - mean(PRRC)` of the kept rows. No proxy language model is trained.
5. **Regression** — fit ridge regression (`λ = 1e-3`) from the sampled weight vectors to proxy losses.
6. **Optimal weight search** — sample `search_samples` new Dirichlet vectors, rank them by predicted loss, average the best 8, and renormalize.
7. **Final selection** — keep the top `keep_ratio` of documents under the optimal weights → `final.jsonl` with `id`, `content`, and `meta_score`.

It does **not** annotate SlimPajama, train proxy models, or fit LightGBM.

## Example walkthrough (document `d1`)

Real `quick.yaml` smoke run (`run-20261224-134350`). LLM scores and selected ids can vary across runs.

### 1. Load inputs

The fixture has five documents: photosynthesis (`d1`), a spam pitch (`d2`), a transformer paragraph (`d3`), a short fox story (`d4`), and gradient descent (`d5`).

```json
{
  "id": "d1",
  "content": "Photosynthesis converts light energy into chemical energy in plants. Chlorophyll absorbs sunlight, water is split, and carbon dioxide is fixed into glucose. This process releases oxygen and supports most food chains."
}
```

### 2. Quality scoring → `scored.jsonl`

On this run, `d1` received `professionalism=1`, `readability=5`, `reasoning=1`, `cleanliness=5`, and `fineweb_edu=4`. Rule features included `word_count=31` and `wiki_overlap≈2.22`.

### 3–6. Proxy runs and optimal weights

All eight proxy subsets on this smoke run selected `d1`, `d3`, and `d5` with proxy loss `≈ 1.833`. The search then produced a 21-d optimal weight vector.

### 7. Final keep → `final.jsonl`

`keep_ratio: 0.5` keeps `ceil(5 * 0.5) = 3` documents:

```json
{
  "id": "d5",
  "content": "Gradient descent updates parameters by moving opposite the loss gradient. ...",
  "meta_score": 3.3257101571943077
}
```

The kept ids on this run were `d5`, `d1`, and `d3`.

`run_summary.json`: `"docs": 5`, `"n_weights": 8`, `"final": 3`.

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

From `meta_rater/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 docs → 21-d scores → Dirichlet search → keep 50%)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock documents, 8 Dirichlet vectors, 200 search samples, flash chat raters). The paper scores SlimPajama-scale corpora with 25 quality metrics. To approximate that **selection** path (not pretraining), do the following.

### 1. Prepare the corpus

Replace `docs.jsonl` with pretraining documents (`id`, `content`). Official code is at [opendatalab/Meta-rater](https://github.com/opendatalab/Meta-rater). Full SlimPajama dumps are not shipped here.

### 2. Raise selection knobs

Create a new YAML (copy `quick.yaml`) and point `docs` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | SlimPajama 627B tokens | 5 mock docs |
| quality metrics | 25 published scores | 16 rule features + 5 LLM raters |
| proxy models | train small LMs, record validation loss | `5 - mean(PRRC)` of the kept subset |
| regressor | LightGBM | ridge regression |
| `keep_ratio` | top-k keep for the target token budget | `0.5` |
| raters | dedicated PRRC / FineWeb-Edu models | `qwen/qwen3.5-flash-02-23` |

Raise `n_weights` and `search_samples`. Point `model` at a stronger rater if you need closer PRRC scores.

### 3. Prefer real proxy training

This stand-in never trains a language model. Paper Meta-rater uses proxy validation loss.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- SlimPajama annotation of 25 quality metrics
- Proxy model training and validation-loss measurement
- LightGBM fitting
- From-scratch pretraining and downstream evals

Also known stand-ins vs the paper: fixture-scale lexical heuristics for overlap / ad / fluency; LLM chat raters instead of dedicated scoring models; PRRC-mean proxy loss instead of trained proxy LMs.
