# metaclip

**Paper:** Demystifying CLIP Data  
**Authors:** Hu Xu, Saining Xie, Xiaoqing Ellen Tan, Po-Yao Huang, Russell Howes, Vasu Sharma, Shang-Wen Li, Gargi Ghosh, Luke Zettlemoyer, Christoph Feichtenhofer (FAIR / Meta AI)  
**arXiv:** [https://arxiv.org/abs/2309.16671](https://arxiv.org/abs/2309.16671)  
**GitHub:** [https://github.com/facebookresearch/MetaCLIP](https://github.com/facebookresearch/MetaCLIP)

## Pipeline description

This project implements the paper’s **MetaCLIP** metadata-curation data path. Given image-text pairs and a list of metadata concepts, it substring-matches captions to concepts, counts coverage, and independently samples with a per-concept cap `t` so head concepts do not dominate the kept set.

Stages:

1. **Load inputs** — image-text pairs (`id`, `image_url`, `text`) and metadata rows (`entry`). Snapshot pairs to `loaded_pairs.jsonl`.
2. **Substring match** — lowercase the caption; keep metadata entries whose lowercase form is a substring of the text. Write `matches.jsonl` (pair fields plus `matched_entries`) and `counts.json` (per-entry match counts).
3. **Independent sampling** — for each matched entry, if the match count is ≤ `t`, keep all of those pairs; otherwise keep each pair independently with probability `t / count` (seeded RNG). If sampling empties a head entry, sample `t` pairs from that entry instead.
4. **Keep / filter** — drop unmatched pairs (`decision: no_match`). Keep a matched pair if its id was selected for **any** of its entries; otherwise `decision: balanced_out`.

It does **not** build CLIP metadata from WordNet / Wikipedia, download CommonCrawl, train CLIP models, or reproduce 400M / 1B / 2.5B curation.

## Example walkthrough (one smoke run)

Below is the real `quick.yaml` run (`t: 2`, `seed: 0`) over the 6-pair fixture. Sampling is stochastic per entry; the ids below are from `run-20261223-040243`.

### 1. Load inputs

Pairs (`pairs.jsonl`):

```json
{"id": "p1", "image_url": "http://ex/1.jpg", "text": "A cute dog playing in the park"}
{"id": "p2", "image_url": "http://ex/2.jpg", "text": "photo of a dog on the sofa"}
{"id": "p3", "image_url": "http://ex/3.jpg", "text": "another photo of dog again"}
{"id": "p4", "image_url": "http://ex/4.jpg", "text": "mountain landscape at sunrise"}
{"id": "p5", "image_url": "http://ex/5.jpg", "text": "random id 99887766 no concepts"}
{"id": "p6", "image_url": "http://ex/6.jpg", "text": "cat photo on a windowsill"}
```

Metadata (`metadata.jsonl`): `dog`, `cat`, `photo`, `mountain`.

### 2. Substring match → `matches.jsonl` and `counts.json`

```json
{"id": "p1", "image_url": "http://ex/1.jpg", "text": "A cute dog playing in the park", "matched_entries": ["dog"]}
{"id": "p2", "image_url": "http://ex/2.jpg", "text": "photo of a dog on the sofa", "matched_entries": ["dog", "photo"]}
{"id": "p5", "image_url": "http://ex/5.jpg", "text": "random id 99887766 no concepts", "matched_entries": []}
```

```json
{"dog": 3, "photo": 3, "mountain": 1, "cat": 1}
```

`dog` and `photo` are head entries (count 3 > `t` 2).

### 3–4. Sample and keep → `kept.jsonl` / `filtered.jsonl`

From that run:

```json
{"id": "p2", "image_url": "http://ex/2.jpg", "text": "photo of a dog on the sofa", "matched_entries": ["dog", "photo"]}
{"id": "p3", "image_url": "http://ex/3.jpg", "text": "another photo of dog again", "matched_entries": ["dog", "photo"]}
{"id": "p4", "image_url": "http://ex/4.jpg", "text": "mountain landscape at sunrise", "matched_entries": ["mountain"]}
{"id": "p6", "image_url": "http://ex/6.jpg", "text": "cat photo on a windowsill", "matched_entries": ["cat", "photo"]}
```

```json
{"id": "p1", "image_url": "http://ex/1.jpg", "text": "A cute dog playing in the park", "matched_entries": ["dog"], "decision": "balanced_out"}
{"id": "p5", "image_url": "http://ex/5.jpg", "text": "random id 99887766 no concepts", "matched_entries": [], "decision": "no_match"}
```

If no pair is kept, the run exits with code 1.

## Prerequisites

- Python 3.10+
- No LLM / API key is required for this pipeline

```bash
pip install -r requirements.txt
```

## Run

From `metaclip/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture pairs + 4 metadata concepts, t=2)
python3 run.py --config io_data/config/quick.yaml

# Accepted by argparse; this pipeline has no LLM I/O
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — no-op flag (accepted for CLI consistency)

There is no resume path: a new timestamped run directory is created each time. `seed` makes sampling reproducible for a given corpus and `t`.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 mock pairs, 4 concepts, `t: 2`). The paper curates hundreds of millions of CommonCrawl image-text pairs against ~500k metadata entries with `t = 20k`. To approximate that **curation** pipeline (not CLIP training or evals), do the following.

### 1. Prepare full pair and metadata corpora

Replace `pairs.jsonl` with web image-text rows (schema: `id`, `image_url`, `text`). Replace `metadata.jsonl` with the MetaCLIP / CLIP concept list (schema: `entry`).

### 2. Raise curation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| pairs | CommonCrawl image-text pool (~1.6B) | 6 mock pairs |
| metadata | ~500k CLIP-derived entries | 4 concepts |
| `t` | 20k (400M / 1B scales); 170k for 2.5B | `2` |
| sampling | subsample head entries to `t`; texts with more matches are more likely kept | independent Bernoulli per entry, then union of selected ids |
| `seed` | n/a in this stand-in | `0` |

Raise `t` toward the paper cap for your pool size.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Building metadata from WordNet synsets, Wikipedia unigrams/bigrams, and CLIP queries
- CommonCrawl download, language ID, and image fetching
- CLIP / OpenCLIP training and zero-shot evals
- Official MetaCLIP inverted-index curation at 400M–2.5B scale

Also known stand-ins vs the paper: toy concept list and `t: 2`; Bernoulli keep-probability `t/count` rather than sampling exactly `t` rows per head entry; a pair kept if selected for any matched entry.
