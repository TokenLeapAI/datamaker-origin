# dfn

**Paper:** Data Filtering Networks  
**Authors:** Alex Fang, Albin Madappally Jose, Amit Jain, Ludwig Schmidt, Alexander Toshev, Vaishaal Shankar  
**arXiv:** [https://arxiv.org/abs/2309.17425](https://arxiv.org/abs/2309.17425)  
**GitHub:** none for a standalone filtering pipeline (CLIP training lives in [apple/axlearn](https://github.com/apple/axlearn); released DFN checkpoints and data are on Hugging Face)

## Pipeline description

This project implements a **smoke-scale stand-in** of DFN-style **image-text alignment filtering**. Given pairs with an `image_caption` and a `text` field, it scores bag-of-words cosine alignment and keeps the top `keep_ratio` fraction.

Stages:

1. **Load pairs** — JSONL `id`, `image_caption`, `text`.
2. **Score alignment** — tokenize both strings (`lib/score.py`: lowercase alphanumeric tokens longer than 1 character) and compute cosine similarity of count vectors. Write `align_score` to `scores.jsonl`.
3. **Keep top fraction** — sort by `align_score` descending, keep `k = max(1, int(n * keep_ratio))` ids, then walk the original order to write `kept.jsonl` / `filtered.jsonl`.

It does **not** train a CLIP DFN, encode real images, or induce DFN-2B / DFN-5B.

## Example walkthrough (one aligned pair, one mismatch)

Real `quick.yaml` smoke run (`run-20261223-053751`). No LLM.

### 1. Load inputs

```json
{
  "id": "p1",
  "image_caption": "a red apple on a wooden table",
  "text": "Fresh red apple sitting on rustic wood table"
}
```

```json
{
  "id": "p2",
  "image_caption": "a red apple on a wooden table",
  "text": "Stock market crashes amid inflation fears"
}
```

### 2. Score → `scores.jsonl`

```json
{
  "id": "p1",
  "image_caption": "a red apple on a wooden table",
  "text": "Fresh red apple sitting on rustic wood table",
  "align_score": 0.6324555320336759
}
```

```json
{
  "id": "p2",
  "image_caption": "a red apple on a wooden table",
  "text": "Stock market crashes amid inflation fears",
  "align_score": 0.0
}
```

### 3. Keep top half → `kept.jsonl` / `filtered.jsonl`

With `keep_ratio: 0.5` and 6 pairs, `k = 3`. Kept ids: `p1`, `p3`, `p5`. Filtered ids: `p2`, `p4`, `p6`. Kept rows keep the same fields as `scores.jsonl`.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `dfn/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture pairs → BoW cosine → keep top 50%)
python3 run.py --config io_data/config/quick.yaml
```

`--print-llm-io` is accepted as a no-op (the pipeline makes no LLM calls).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 caption/text pairs, bag-of-words cosine, `keep_ratio: 0.5`). The paper trains a CLIP **data filtering network** on high-quality image-text data and applies it to CommonPool-scale pools (DFN-2B keeps about the top 15% of 12.8B pairs). To approximate that **filtering** path (not CLIP training or ImageNet evals), do the following.

### 1. Prepare a full pair pool

Replace `documents.jsonl` with candidate pairs. This stand-in still expects text `image_caption` rather than pixels. A faithful DFN would encode images and captions with a CLIP-style model.

### 2. Raise keep selectivity

Create a new YAML (copy `quick.yaml`) and scale:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| pool | DataComp CommonPool 12.8B (DFN-2B) / ~42B (DFN-5B) | 6 mock pairs |
| scorer | CLIP ViT-B/32 DFN cosine of image vs text embeddings | BoW cosine of caption vs text |
| keep rule | threshold ≈ top 15% for DFN-2B | `keep_ratio: 0.5` |
| DFN training | HQITP-350M + COCO / Flickr / ImageNet fine-tune | not implemented |

Lower `keep_ratio` toward `0.15` if you want a paper-like keep fraction on a large dump. Swap in a real CLIP scorer outside this repo if you need embedding alignment.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training or fine-tuning a DFN / CLIP filter
- Image encoding, DataComp pools, and DFN-2B / DFN-5B induction
- Induced CLIP training and zero-shot ImageNet / DataComp evals
- Official AXLearn training configs and Hugging Face checkpoint conversion

Also known stand-ins vs the paper: caption text instead of images; bag-of-words cosine instead of CLIP embeddings; keep-ratio ranking instead of a calibrated similarity threshold.
