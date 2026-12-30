**Paper:** How to Train Long-Context Language Models (Effectively)  
**Authors:** Tianyu Gao, Alexander Wettig, Howard Yen, Danqi Chen  
**Venue:** ACL 2025

# ProLong (`prolong`)

Minimal reimplementation of the ProLong long-context data recipe: repo/textbook concatenation, 64K/512K-style length filters, ShortMix packing, and the final 30/30/3/37 stage mix.

Does **not** train ProLong models or run HELMET.

```bash
pip install -r requirements.txt
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
