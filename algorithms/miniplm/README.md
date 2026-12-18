# MiniPLM (`miniplm`)

Minimal quick-run of **difference sampling** from
[MiniPLM: Knowledge Distillation for Pre-training Language Models](https://arxiv.org/abs/2410.17215)
(Gu et al., ICLR 2025). Data-curation portion only, adapted from
[thu-coai/MiniPLM](https://github.com/thu-coai/MiniPLM).

From tiny documents, this project:

1. Samples a reference subset \(D_{\mathrm{ref}}\)
2. Fits a unigram stand-in for the tiny reference LM
3. Scores teacher quality via OpenRouter (log-prob proxy)
4. Computes reward \(r=\log p-\log p_{\mathrm{ref}}\), drops \(r<0\), keeps top-`sampling_ratio`

It does **not** train Qwen teacher/ref/student models, process The Pile, or run LM eval harnesses.

See [data_docs/](data_docs/README.md) for schemas.

## Supported tasks

- Offline difference-sampling curation of pre-training text

## Prerequisites

- Python 3.10+
- `OPENAI_API_KEY` (OpenRouter-compatible base URL default)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

See `io_data/config/quick.yaml` and `data_docs/config_doc.md`.
Key knobs: `sampling_ratio`, `ref_fraction`, `model`.

## Outputs

Under `io_data/output_data/run-<timestamp>/`:

- `loaded_docs.jsonl`, `d_ref.jsonl`, `ref_priors.json`, `scores.jsonl`
- `kept.jsonl`, `filtered.jsonl`, `run_summary.json`, `run.log`
