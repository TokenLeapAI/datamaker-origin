**Paper:** Ontology-Free General-Domain Knowledge Graph-to-Text Generation Dataset Synthesis using Large Language Model  
**Authors:** Daehui Kim, Deokhyung Kang, Sangwon Ryu, Gary Geunbae Lee  
**Venue:** ACL 2026

# WikiOFGraph (`wiki_of_graph`)

Minimal reimplementation of ontology-free graph-to-text synthesis: Wikipedia first-sentence collection, ICL triplet extraction, and Data-QuestEval-style consistency filtering.

Does **not** download Wikipedia, run Llama-3-70B locally, train T5, or execute the official QuestEval checkpoints.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
