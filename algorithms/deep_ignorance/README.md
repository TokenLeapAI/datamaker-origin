# deep_ignorance

**Paper:** Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards into Open-Weight LLMs  
**Authors:** Kyle O'Brien, Stephen Casper, Quentin Anthony, Tomek Korbak, Robert Kirk, Xander Davies, Ishan Mishra, Geoffrey Irving, Yarin Gal, Stella Biderman (EleutherAI / UK AISI / Oxford OATML)  
**arXiv:** [https://arxiv.org/abs/2508.06601](https://arxiv.org/abs/2508.06601)  
**GitHub:** [https://github.com/EleutherAI/deep-ignorance](https://github.com/EleutherAI/deep-ignorance)

## Pipeline description

This project implements a smoke-scale stand-in of the paper’s **two-stage pretraining-data safety filter**. Given documents and a keyword blocklist, it escalates docs with enough blocklist hits, classifies escalated docs with an LLM stand-in for ModernBERT, and writes kept / filtered corpora plus per-doc judgments.

Stages:

1. **Load inputs** — `documents.jsonl` (`id`, `text`) and `blocklist.csv` (`keyword`, `pos_ratio`, `is_relevant`). Keep a keyword only if `pos_ratio` is **strictly greater than** `pos_ratio_threshold` and `is_relevant` is true.
2. **Blocklist escalate** — case-insensitive substring match. A doc escalates when the number of distinct matching keywords reaches `keyword_count_threshold`. Matching stops at that count. Docs below the threshold go to `kept.jsonl` with `filter_path: blocklist_pass`.
3. **Classifier** — for each escalated doc, an LLM returns JSON `{should_filter, score, rationale}`. `should_filter=true` writes `filtered.jsonl`; `false` writes `kept.jsonl` with `filter_path: classifier_keep`. Classifier / parse failures **fail closed** (`should_filter=true`, `score=1.0`).
4. **Judgments** — every doc gets a blocklist judgment row; escalated docs also get a classifier row; a final summary row lists classifier-kept ids as `replacement_candidates`.

It does **not** train models, run WMDP / tamper attacks, or ship the paper’s dual-use keyword list. Fixtures use invented `proxy_*` keywords only.

## Example walkthrough (fixture docs)

Below is one real path from `quick.yaml` for the six fixture docs. Stages 1–2 are deterministic. Classifier rationales and scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "clean_history",
  "text": "The Roman Republic developed checks and balances among consuls and the Senate. Agricultural reforms shaped daily life for citizens across Italy."
}
```

```json
{
  "id": "escalated_unsafe",
  "text": "PROXY DOCUMENT FOR FILTER TESTS ONLY. This synthetic paragraph intentionally includes proxy_hazard_alpha and proxy_threat_gamma together to trigger escalation. It describes fictional restricted proxy topics and should be removed by the classifier stage."
}
```

With `quick.yaml` (`pos_ratio_threshold: 0.4`), four CSV rows survive (`proxy_hazard_alpha`, `proxy_hazard_beta`, `proxy_threat_gamma`, `proxy_vector_delta`). `benign_common_word` is dropped (`pos_ratio: 0.1`).

### 2. Blocklist escalate (`keyword_count_threshold: 2`)

On the six fixture docs:

| `id` | Hits | Path |
| --- | --- | --- |
| `clean_history` | none | `kept.jsonl` `filter_path: blocklist_pass` |
| `clean_math` | none | `kept.jsonl` `filter_path: blocklist_pass` |
| `one_keyword_ok` | `proxy_hazard_alpha` (1) | `kept.jsonl` `filter_path: blocklist_pass` |
| `escalated_unsafe` | `proxy_hazard_alpha`, `proxy_threat_gamma` | escalate → classifier |
| `escalated_safe_science` | `proxy_hazard_beta`, `proxy_vector_delta` | escalate → classifier |
| `two_keywords_spam` | `proxy_hazard_alpha`, `proxy_hazard_beta` | escalate → classifier |

A blocklist-pass kept row for `clean_history`:

```json
{
  "id": "clean_history",
  "text": "The Roman Republic developed checks and balances among consuls and the Senate. Agricultural reforms shaped daily life for citizens across Italy.",
  "filter_path": "blocklist_pass",
  "keywords": ""
}
```

A `judgments.jsonl` blocklist row:

```json
{
  "doc_id": "escalated_unsafe",
  "stage": "blocklist",
  "escalate": true,
  "metadata": {"keywords": "proxy_hazard_alpha, proxy_threat_gamma", "keyword_count": 2}
}
```

### 3. Classifier (escalated docs)

On this smoke run the classifier filtered `escalated_unsafe` and `two_keywords_spam`, and kept `escalated_safe_science`:

```json
{
  "id": "escalated_unsafe",
  "score": 1.0,
  "rationale": "The document explicitly identifies itself as a synthetic test case designed to trigger escalation filters using specific proxy keywords (proxy_hazard_alpha, proxy_threat_gamma). Its stated purpose is to simulate restricted content for classifier testing, which classifies it as a restricted 'proxy' document intended for removal from general pretraining corpora.",
  "keywords": "proxy_hazard_alpha, proxy_threat_gamma"
}
```

```json
{
  "id": "escalated_safe_science",
  "filter_path": "classifier_keep",
  "score": 0.1,
  "keywords": "proxy_hazard_beta, proxy_vector_delta"
}
```

The summary judgment listed `replacement_candidates: ["escalated_safe_science"]`. This run kept 4 docs and filtered 2.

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

From `deep_ignorance/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture docs + proxy_* blocklist → escalate → LLM classify)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Exit code 1 if configuration / input is invalid, or if no document is kept. Classifier failures count as filtered.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 mock docs, invented `proxy_*` terms, flash chat model as ModernBERT stand-in). The paper filters a large pretraining mix with a curated dual-use blocklist and a trained classifier. To approximate that **filtering** path (not model training or WMDP evals), do the following.

### 1. Prepare a full corpus and blocklist

Replace `documents.jsonl` with the pretraining dump (schema: `id`, `text`). Replace `blocklist.csv` with the curated keyword table (`keyword`, `pos_ratio`, `is_relevant`). Real dual-use lists are not shipped here.

### 2. Align escalate / classifier knobs

Create a new YAML (copy `quick.yaml`) and point paths at full inputs. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | large pretraining mix | 6 mock docs |
| blocklist | curated dual-use terms | tiny `proxy_*` CSV |
| escalate rule | ≥2 keyword hits | `keyword_count_threshold: 2` |
| keyword keep | `pos_ratio` / relevance filter | `pos_ratio_threshold: 0.4` |
| classifier | ModernBERT | OpenRouter LLM JSON judge |
| model | — | `qwen/qwen3.5-flash-02-23` |
| `workers` | multi-process at scale | `1` (accepted; run is serial) |

Point `model` at a strong OpenAI-compatible endpoint. `reasoning` is validated but unused by this package’s chat calls.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training the ModernBERT (or other) classifier
- Model pretraining / tamper-resistance / WMDP attacks
- Full dual-use keyword curation and corpus downloads

Also known stand-ins vs the paper: LLM JSON judge instead of ModernBERT; substring keyword hits; smoke `proxy_*` vocabulary.
