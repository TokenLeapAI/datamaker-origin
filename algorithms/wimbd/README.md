# wimbd

**Paper:** What’s In My Big Data?  
**Authors:** Yanai Elazar, Akshita Bhagia, Ian Magnusson, Abhilasha Ravichander, Dustin Schwenk, Alane Suhr, Pete Walsh, Dirk Groeneveld, Luca Soldaini, Sameer Singh, Hannaneh Hajishirzi, Noah A. Smith, Jesse Dodge (Allen Institute for AI / UW / UC Berkeley / UC Irvine)  
**arXiv:** [https://arxiv.org/abs/2310.20707](https://arxiv.org/abs/2310.20707)  
**GitHub:** [https://github.com/allenai/wimbd](https://github.com/allenai/wimbd)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **WIMBD** corpus audit. Given documents and a small benchmark list, it reports exact MD5 duplicates, top word n-grams, regex PII hits (email / phone / IP), and an upper-bound contamination check that flags a benchmark if every `inputs` string appears in one document.

Stages:

1. **Load** — `documents.jsonl` (`id`, `text`) and `benchmarks.jsonl` (`id`, `inputs`); snapshot documents to `loaded.jsonl`.
2. **Exact duplicates** — MD5 of each document’s `text`. Write `dup_report.jsonl`. `dup_groups` counts hashes shared by more than one id.
3. **N-gram counts** — lowercase tokens matching `[a-z0-9]+` or `?+`; count `ngram_n`-grams across the corpus. Write the top 20 to `ngrams.json`.
4. **PII regex** — email, phone, and IPv4 patterns. Write one `pii_hits.jsonl` row per document (`hits`, `n_hits`).
5. **Contamination (upper bound)** — a benchmark is contaminated if some document contains **all** of its `inputs` strings as substrings. Write `contamination.jsonl` and `run_summary.json`.

The default `quick.yaml` run is LLM-free. It does **not** build Elasticsearch indexes, run MapReduce over terabytes, or reproduce the 10-corpus / 35TB study.

## Example walkthrough (duplicates, PII, one contaminated benchmark)

Real `quick.yaml` smoke run (`run-20261223-160154`). No LLM.

### 1. Load inputs

```json
{
  "id": "d1",
  "text": "The capital of France is Paris. Contact admin@example.com for details."
}
```

`d3` repeats `d1`. `d2` is punctuation boilerplate. `d4` contains an IP and a phone number. Benchmarks:

```json
{"id": "boolq_sample", "inputs": ["The capital of France is Paris"]}
{"id": "rte_sample", "inputs": ["football match", "completely missing phrase XYZ"]}
```

### 2. Exact duplicates → `dup_report.jsonl`

```json
{"id": "d1", "md5": "eaad3e3a6e612470e6e5125bf18c426b"}
{"id": "d3", "md5": "eaad3e3a6e612470e6e5125bf18c426b"}
```

`dup_groups: 1`.

### 3. N-grams → `ngrams.json`

With `ngram_n: 2`, the top bigrams are the duplicated capital-of-France span (`the capital`, `capital of`, `of france`, …), each with count `2`. Unique bigrams on this fixture: `38`.

### 4. PII → `pii_hits.jsonl`

```json
{
  "id": "d1",
  "hits": {"email": ["admin@example.com"], "phone": [], "ip": []},
  "n_hits": 1
}
```

```json
{
  "id": "d4",
  "hits": {"email": [], "phone": ["555-123-4567"], "ip": ["192.168.1.10"]},
  "n_hits": 2
}
```

`docs_with_pii: 3` (`d1`, `d3`, `d4`).

### 5. Contamination → `contamination.jsonl`

```json
{"benchmark_id": "boolq_sample", "contaminated": true, "docs": ["d1", "d3"]}
{"benchmark_id": "rte_sample", "contaminated": false, "docs": []}
```

`boolq_sample` hits because `"The capital of France is Paris"` is a substring of `d1` and `d3`. `rte_sample` misses because no document contains `completely missing phrase XYZ`. `run_summary.json`: `"docs": 5`, `"contaminated_benchmarks": 1`.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `wimbd/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture docs + 2 toy benchmarks → dups / n-grams / PII / contamination)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock docs, 2 toy benchmarks, in-memory MD5 / regex / substring checks). The paper audits **>35TB** across 10 corpora with Elasticsearch search and MapReduce counts. To approximate that **audit** path (not model training), do the following.

### 1. Prepare a corpus and benchmark inputs

Replace `documents.jsonl` with the corpus under audit (schema: `id`, `text`). Replace `benchmarks.jsonl` with eval items whose `inputs` list is the set of strings that must co-occur in one document. Full C4 / Pile / RedPajama dumps and the 82 PromptSource tasks are not shipped here.

### 2. Raise audit knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpora | 10 English corpora, >35TB | 5 mock docs |
| duplicates | MD5 document hashes at corpus scale | in-memory MD5 |
| n-grams | \(n \in \{1,2,3,10\}\) plus compressed counts | `ngram_n: 2`, exact top-20 |
| PII | email / phone / IP regex | same three patterns |
| contamination | all benchmark input fields in one document (upper bound) | same rule on 2 toy items |

This runner holds the whole corpus in memory. Paper-scale dumps need the official WIMBD count / search stack.

### 3. Prefer the official toolkit at corpus scale

Use [allenai/wimbd](https://github.com/allenai/wimbd) and the WIMBD portal for Elasticsearch search, compressed n-gram counts, and the published 16 analyses.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Elasticsearch indexing and interactive search
- MapReduce / compressed counts and Bloom-filter sketches
- Toxicity classifiers and domain-distribution analyses
- Manual precision checks of PII / toxicity hits
- The 10-corpus comparison tables and 82-benchmark contamination study

Also known stand-ins vs the paper: in-memory exact counts; contamination uses raw substring match on `inputs` only (outputs ignored, as in the paper’s upper bound); n-gram tokenizer keeps `?` runs so boilerplate like `??????????` is visible.
