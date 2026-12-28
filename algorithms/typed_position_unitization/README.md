**Paper:** Decomposing Unitization and Typing for Efficient and Consistent Span-Bound Concept Annotation  
**Authors:** Nupoor Gandhi, Michael Bada, Emma Strubell  
**Venue:** ACL 2026

# Typed Position Unitization (`typed_position_unitization`)

Minimal reimplementation of decomposed concept annotation: gold-span preprocessing, random typed-position markers, span inference from marked positions, gold/gold-like merge, and tiny silver NER.

Does **not** fine-tune boundary or NER models.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/` with per-stage artifacts, `final.jsonl`, `run_summary.json`, and `run.log`. `--print-llm-io` dumps every LLM prompt and response (off by default).
