**Paper:** Untie the Knots: An Efficient Data Augmentation Strategy for Long-Context Pre-Training in Language Models  
**Authors:** Junfeng Tian, Da Zheng, Yang Chen, Rui Wang, Colin Zhang, Debing Zhang  
**Venue:** ACL 2025

# Untie the Knots (`untie_the_knots`)

Minimal reimplementation of UtK data curation and augmentation: safety/PII/quality filtering, tokenization, sequence packing, chunking, knot tokens, shuffle, and backtracing labels.

Does **not** train Qwen2/Llama models or run RULER / LV-Eval / InfiniteBench.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` prints every quality-classifier prompt and response.
