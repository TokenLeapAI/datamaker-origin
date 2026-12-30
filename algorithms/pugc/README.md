**Paper:** Aligning Large Language Models with Implicit Preferences from User-Generated Content  
**Authors:** Zhaoxuan Tan, Zheng Li, Tianyi Liu, Haodong Wang, Hyokun Yun, Ming Zeng, Pei Chen, Zhihan Zhang, Yifan Gao, Ruijie Wang, Priyanka Nigam, Bing Yin, Meng Jiang  
**Venue:** ACL 2025

# PUGC (`pugc`)

Minimal reimplementation of PUGC preference-data synthesis: UGC quality scoring, reader-instruction generation, relevance filtering, policy sampling, and reference-based reward pairing.

Does **not** run DPO/SimPO or AlpacaEval.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
