**Paper:** EMSDialog: Synthetic Multi-person Emergency Medical Service Dialogue Generation from Electronic Patient Care Reports via Multi-LLM Agents  
**Authors:** Xueren Ge, Sahil Murtaza, Anthony Cortez, Homa Alemzadeh  
**Venue:** ACL 2026

# EMSDialog (`emsdialog`)

Minimal reimplementation of EMSDialog synthetic multi-person EMS dialogue generation from structured ePCRs: concept/GCS extraction, topic-flow planning, dialogue generation, and iterative refinement with concept, topic-flow, and style checkers.

Does **not** download the real ePCR corpus, run local Qwen3-32B, MedSpaCy/GatorTron, or train diagnosis models.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
