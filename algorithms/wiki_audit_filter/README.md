# wiki_audit_filter

**Paper:** How Good is Your Wikipedia? Auditing Data Quality for Low-resource and Multilingual NLP  
**Authors:** Kushal Tatariya, Artur Kulmizev, Wessel Poelman, Esther Ploeger, Marcel Bollmann, Johannes Bjerva, Jiaming Luo, Heather Lent, Miryam de Lhoneux (KU Leuven / UCLouvain / Aalborg University / Linköping University / Google Translate)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/akulmizev/texieve](https://github.com/akulmizev/texieve)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s Wikipedia quality audit. Given articles plus ISO-15924 script mappings, it strips off-script characters, exact-deduplicates, MinHash near-deduplicates, and assigns 4-tier k-means quality ranks from remaining document and character rates.

Stages:

1. **Load** — `articles.jsonl` and `wiki_mappings.json`; snapshot articles to `loaded.jsonl`. Unknown languages fall back to Latin (`Latn`).
2. **Script filtering** — keep characters in the edition’s scripts plus neutral marks / punctuation / digits. Drop a row if the filtered text is empty → `script_filtered.jsonl`, `script_decisions.jsonl`.
3. **Exact-match dedup** — per language, hash tokenized text with MD5. Keep the first id; later copies go to `exact_dropped.jsonl`.
4. **MinHash dedup** — per language, unigram (or `n_shingles`) shingles, `minhash_perms` signatures. Drop a row if estimated Jaccard vs a kept article is **>** `jaccard_threshold` → `minhash_dedup.jsonl`, `minhash_dropped.jsonl`.
5. **Retention audit + k-means tiers** — per edition, compute remaining document and character percentages vs the raw dump. Cluster those 2-D points with k-means (`kmeans_k`, default 4) and rank clusters by mean retention. Write `edition_stats.jsonl`, `quality_tiers.json`, and `final.jsonl` with each kept article’s `tier`.

This pipeline makes **no LLM calls**. It does **not** download full Wikipedia dumps or train DeBERTa / BERT / XLM-R.

## Example walkthrough (one Cherokee article, one Yoruba exact dup)

Real `quick.yaml` smoke run (`run-20261222-133853`). Script filtering, hashes, and MinHash estimates are deterministic for a fixed fixture and seed.

### 1. Load inputs

```json
{
  "id": "chr-1",
  "title": "ᎠᎴᏆᏗᏍᎬ",
  "lang": "chr",
  "text": "ᎠᎴᏆᏗᏍᎬ ᎠᏰᎵ ᎤᏪᏘ ᎤᎾᏙᏢᏅ. Alexander Fleming discovered penicillin in London in 1928."
}
```

The fixture has 13 articles across German, Yoruba, Cherokee, and Cebuano. Yoruba has three identical index pages. Cebuano `ceb-2` is a near-copy of `ceb-1`. Cherokee `chr-3` is an English stub.

### 2. Script filter → `script_filtered.jsonl`

`chr-1` lost the Latin clause and kept Cherokee plus `1928.`:

```json
{
  "id": "chr-1",
  "lang": "chr",
  "text": "ᎠᎴᏆᏗᏍᎬ ᎠᏰᎵ ᎤᏪᏘ ᎤᎾᏙᏢᏅ. 1928.",
  "chars_removed_script": 53
}
```

`chr-3` became empty after Latin removal and was dropped (`dropped_empty: true`). 12 articles survived.

### 3. Exact dedup → `exact_dedup.jsonl`

Yoruba `yo-2` and `yo-3` matched `yo-1` (`Ìtọ́kasí`) and were dropped. 10 articles survived.

### 4. MinHash → `minhash_dedup.jsonl`

Cebuano `ceb-2` was a near-duplicate of `ceb-1` (`jaccard_est: 0.9844` > `0.85`) and was dropped. 9 articles survived.

### 5. Tiers → `final.jsonl`

Remaining rates on this fixture:

| Edition | Remaining docs | Remaining chars | Tier |
| --- | --- | --- | --- |
| German | 100% | 100% | 1 |
| Yoruba | 50% | 86.2% | 2 |
| Cebuano | 66.7% | 58.3% | 3 |
| Cherokee | 66.7% | 38.0% | 4 |

```json
{
  "id": "de-1",
  "title": "Berlin",
  "lang": "de",
  "text": "Berlin ist die Hauptstadt und ein Land der Bundesrepublik Deutschland. Die Stadt liegt an der Spree.",
  "chars_removed_script": 0,
  "exact_hash": "f4bc7296ce3a531f42c2645c5d3dea4c",
  "tier": 1
}
```

`run_summary.json` counts: `"loaded": 13`, `"script_kept": 12`, `"exact_kept": 10`, `"minhash_kept": 9`, `"final": 9`.

## Prerequisites

- Python 3.10+

```bash
pip install -r requirements.txt
```

No API key is required.

## Run

From `wiki_audit_filter/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (13 fixture articles → script filter → exact / MinHash dedup → 4-tier audit)
python3 run.py --config io_data/config/quick.yaml
```

- **`--print-llm-io`** — accepted for pipeline compatibility; this project makes no LLM calls

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every article is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (13 mock articles, 4 editions, 64 MinHash permutations, k-means on those four editions). The paper audits 340+ non-English Wikipedias (~65M articles), removes 11.68% of characters and 29.36% of documents, and ranks every edition into 4 quality tiers. To approximate that **filter + audit** path (not model training or downstream evals), do the following.

### 1. Prepare Wikipedia dumps and script mappings

Replace `articles.jsonl` with article rows (`id`, `title`, `lang`, `text`). Replace `wiki_mappings.json` with per-language ISO-15924 scripts. Full Wikipedia dumps are not shipped here. Official tooling is at [akulmizev/texieve](https://github.com/akulmizev/texieve).

### 2. Keep paper filter knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | all non-English Wikipedias | 13 mock articles |
| script filter | ISO-15924 per language | fixture mappings for `de` / `yo` / `chr` / `ceb` |
| exact dedup | hash identical article text | same, per language |
| MinHash | Jaccard > 0.85 | `jaccard_threshold: 0.85`, `minhash_perms: 64`, `n_shingles: 1` |
| tiers | k-means, k=4, remaining docs and chars | `kmeans_k: 4` on 4 fixture editions |

Point `wiki_mappings` at a complete language → scripts table so unknown codes do not fall back to Latin.

### 3. Rank editions after filtering, not before

Tiers use **post-filter retention**. An edition that loses most documents or characters to script cleanup or bot-style duplicates lands in a lower tier even if the raw dump is large.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full Wikipedia dump download and 340-language coverage
- DEPTH+ / bot-ratio / entropy validation
- Tiny DeBERTa monolingual pretraining, XLM-R language adaptation, and Base BERT multilingual pretraining
- SIB200, BELEBELE, XNLI, MasakhaNER, and AfriSenti evals

Also known stand-ins vs the paper: 13-article fixture instead of full dumps; a compact MinHash implementation instead of texieve LSH at corpus scale; k-means on four editions, so fixture tiers are only a smoke illustration of the ranking rule.
