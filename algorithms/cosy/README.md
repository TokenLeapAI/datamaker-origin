**Paper:** CoSy: Conversational Synthesis for Grounded Question Answering  
**Authors:** Patrick Huber, Arash Einolghozati, Rylan Conway, Kanika Narang, Matt Smith, Waqar Nayyar, Adithya Sagar, Ahmed Aly, Akshat Shrivastava  
**Venue:** ACL 2026

# CoSy (`cosy`)

Minimal reimplementation of conversational synthesis for grounded QA: seed-document filtering, Markov sampling over conversation links, turn-by-turn grounded QA generation with style and coreference, and cheap conversation curation.

Does **not** download CoQA/QuAC/web corpora, run Llama-3 70B locally, or train student models.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
