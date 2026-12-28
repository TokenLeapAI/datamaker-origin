**Paper:** Biomed-Enriched: Data-Efficient Biomedical Pretraining via Paragraph-Level Annotation  
**Authors:** Rian Touchent, Nathan Godey, Éric de la Clergerie  
**Venue:** ACL 2026

# Biomed-Enriched (`biomed_enriched`)

Minimal reimplementation of Biomed-Enriched paragraph curation: token filtering, LLM type/domain/educational annotation, language ID, corpus variants, and clinical-case extraction.

Does **not** download PMC, train XLM-RoBERTa, or continue pre-training.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
