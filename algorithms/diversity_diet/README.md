**Paper:** A Diversity Diet for a Healthier Model: A Case Study of French ModernBERT  
**Authors:** Louis Estève, Christophe Servan, Thomas Lavergne, Agata Savary  
**Venue:** ACL 2026

# Diversity Diet (`diversity_diet`)

Minimal reimplementation of the French ModernBERT diversity diet: sentence normalization, BASE/EXTENSION split, Algorithm 1 patient add-only entropy sampling, and a same-size random control.

Does **not** pre-train ModernBERT or download Wikipedia/OPUS.

```bash
pip install -r requirements.txt
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` is accepted; this pipeline makes no LLM calls.
