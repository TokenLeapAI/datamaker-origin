**Paper:** Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset  
**Authors:** Dan Su, Kezhi Kong, Ying Lin, Joseph Jennings, Brandon Norick, Markus Kliegl, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro  
**Venue:** ACL 2025

# Nemotron-CC (`nemotron_cc`)

Minimal reimplementation of Nemotron-CC: Justext extraction, English filtering, dedup, ensemble quality bucketing, selective heuristic filters, and Appendix H synthetic rewrites with postprocessing.

Does **not** train 8B models, download Common Crawl snapshots, or train the production quality classifiers.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` prints every quality and synthesis prompt/response.
