# got_d

**Paper:** Get More for Less: Principled Data Selection for Warming Up Fine-Tuning in LLMs  
**Authors:** Feiyang Kang, Hoang Anh Just, Yifan Sun, Himanshu Jahagirdar, Yuanzhi Zhang, Rongxing Du, Anit Kumar Sahu, Ruoxi Jia (Virginia Tech / Columbia / Amazon)  
**arXiv:** [https://arxiv.org/abs/2405.02774](https://arxiv.org/abs/2405.02774)  
**GitHub:** [https://anonymous.4open.science/r/DV4LLM-D761/](https://anonymous.4open.science/r/DV4LLM-D761/) (paper artifact link; this project is a fixture-scale stand-in)

## Pipeline description

This project implements a **minimal stand-in** of the paper’s **GOT-D** warm-up data selection. Given a small target set and a candidate pool, it embeds both with bag-of-words counts, scores each candidate by mean L2 distance to the targets (a stand-in for negative OT-distance gradients), and keeps the top-`select_k` rows for a later warm-up fine-tune.

Stages:

1. **Load** — `target.jsonl` and `candidates.jsonl` (`id`, `text`); snapshot to `loaded_target.jsonl` / `loaded_candidates.jsonl`.
2. **Embed** — build a shared vocab of the 256 most frequent `[a-z0-9]+` tokens; each text becomes a length-normalized count vector. Write `embeddings.json` (vocab size and counts; vectors are not stored).
3. **Score** — `mean_ot_cost` is the mean L2 distance from the candidate vector to every target vector; `ot_grad_score` is `-mean_ot_cost`. Write `scores.jsonl`.
4. **Select top-k** — rank by `ot_grad_score` descending and keep `min(select_k, n_candidates)` ids (at least 1 if any candidates exist). Write `kept.jsonl` / `filtered.jsonl`.

The default `quick.yaml` run is LLM-free. It does **not** fine-tune DistilBERT, solve entropy-regularized OT, run GPU selection, or pre-fine-tune / fine-tune LMs.

## Example walkthrough (one kept candidate)

Real `quick.yaml` smoke run (`run-20261223-160154`). No LLM.

### 1. Load inputs

Target fixture `t1`:

```json
{
  "id": "t1",
  "text": "Clinical trial results for oncology drug efficacy and patient survival rates"
}
```

Candidate fixture `c2`:

```json
{
  "id": "c2",
  "text": "PubMed-style note on chemotherapy response biomarkers in breast cancer"
}
```

The run loads 2 targets and 5 candidates. Shared vocab size on this fixture: `55`.

### 2–3. BoW embed + distance score → `scores.jsonl`

```json
{
  "id": "c2",
  "text": "PubMed-style note on chemotherapy response biomarkers in breast cancer",
  "mean_ot_cost": 0.42258986960825734,
  "ot_grad_score": -0.42258986960825734
}
```

Other candidate costs on this run: `c4 ≈ 0.4346`, `c5 ≈ 0.4354`, `c1 ≈ 0.4367`, `c3 ≈ 0.4489`. Lower cost (higher `ot_grad_score`) is closer to the biomedical targets.

### 4. Select top-k → `kept.jsonl`

With `select_k: 2`, the run keeps `c2` and `c4`:

```json
{
  "id": "c2",
  "text": "PubMed-style note on chemotherapy response biomarkers in breast cancer",
  "mean_ot_cost": 0.42258986960825734,
  "ot_grad_score": -0.42258986960825734
}
```

`c1`, `c3`, and `c5` go to `filtered.jsonl` with the same score fields. If nothing is kept, the run exits with code 1.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `got_d/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 target + 5 candidate fixtures → BoW distance → top-2)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 biomedical target lines, 5 mixed candidates, BoW L2 ranking, `select_k: 2`). The paper selects 10K–150K warm-up examples from millions of unlabeled rows using DistilBERT embeddings and OT gradients. To approximate that **selection** path (not model training), do the following.

### 1. Prepare target and candidate pools

Replace `target.jsonl` with a small labeled (or unlabeled) sample of the downstream task distribution, and `candidates.jsonl` with the open unlabeled pool (schema: `id`, `text`). Paper sources include OpenWebText, Wikipedia, and PubMed; those dumps are not shipped here.

### 2. Raise the selection budget

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| target | small task train set (e.g. 2.5K–5K) | 2 mock biomedical lines |
| candidates | ~8M–20M unlabeled rows | 5 mock lines |
| embedding | DistilBERT (task-tuned) | bag-of-words counts, vocab ≤ 256 |
| selection score | OT-distance gradient (Sinkhorn, GPU) | negative mean L2 to targets |
| budget | 10K–150K | `select_k: 2` |

Raise `select_k` to your warm-up budget. Pairwise BoW over a paper-scale pool is only a smoke stand-in.

### 3. Prefer the paper’s OT selector

For DistilBERT embeddings and GPU OT, use the paper artifacts at [anonymous.4open.science/r/DV4LLM-D761](https://anonymous.4open.science/r/DV4LLM-D761/). This package only ranks candidates by BoW distance.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- DistilBERT embedding and optional task fine-tuning of the embedder
- Entropy-regularized optimal transport and per-sample OT gradients
- Domain pre-filter by preliminary OT distance
- Pre-fine-tuning and targeted fine-tuning of GPT-2 / BERT / GPT-Neo
- Detoxification, domain-adaptation, GLUE, and zero-shot evals

Also known stand-ins vs the paper: BoW L2 instead of DistilBERT + OT; target rows are used as unlabeled text only; selection is a hard top-k rather than a sampled warm-up distribution.
