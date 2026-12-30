**Paper:** KoLegalQA: A Korean Legal QA Dataset for Trustworthy and Explanation-Grounded Legal AI  
**Authors:** Yongtae Lee, Surin Lee, Sumin Kim, S M Wahidur Rahman, Heung-No Lee  
**Venue:** ACL 2026

# KoLegalQA (`kolegalqa`)

Minimal reimplementation of Korean legal QA curation: multi-source HTML cleanup, MOLEG interpretation linking, statute/clause annotation, duplicate removal, and an 80/20 split.

Does **not** crawl government sites, train legal LLMs, or run G-Eval / human evaluation.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` is accepted for pipeline compatibility; this curation path is rule-based and makes no LLM calls.
