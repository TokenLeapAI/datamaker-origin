**Paper:** A First Step towards Dialog Simulation with Grounded Dialog Graphs  
**Authors:** Michael Ginn, Matt Pauk, Tava Reese, Sameer Gupta, Giuseppe Castelucci, Kevin Small, Alessandro Moschitti, Derek Palmer, Martha Palmer, Alexis Palmer, Maria Leonor Pacheco  
**Venue:** ACL 2026

# Grounded Dialog Graphs (`grounded_dialog_graphs`)

Minimal reimplementation of dialog simulation from Stack Exchange-style posts: vote and length filters, statement decomposition, dialog-graph construction, and Gricean graph traversal into multi-turn transcripts.

Does **not** download Stack Exchange dumps, run GPT-5.2, or train models.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
