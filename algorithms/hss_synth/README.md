**Paper:** HSS-Synth: Humanities and Social Sciences Data Synthesis for LLMs  
**Authors:** Ru Peng, Tianyu Zhao, Xijun Gu, Zhiting Fan, Haokai Xu, Jinyang Zhang, Yawen Zeng, Yihong Zhuang, Kexin Yang, Junyang Lin, Dayiheng Liu, Junbo Zhao  
**Venue:** ACL 2026

# HSS-Synth (`hss_synth`)

Minimal reimplementation of HSS-Synth: source sampling, heuristic filtering, HSS domain classification, rubric quality rating, text refinement, instruction backtranslation, Q&A alignment, and teacher-forced answering.

Does **not** download SlimPajama, run local Qwen3-30B, or train models.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
