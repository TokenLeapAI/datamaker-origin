**Paper:** Enhancing Unsupervised Sentence Embeddings via Knowledge-Driven Data Augmentation and Gaussian-Decayed Contrastive Learning  
**Authors:** Peichao Lai, Zhengfeng Zhang, Wentao Zhang, Fangcheng Fu, Bin Cui  
**Venue:** ACL 2025

# GCSE (`gcse`)

Minimal reimplementation of GCSE knowledge-driven data augmentation: entity extraction, KG construction, rewrite/antisense/entity/quantity synthesis, and α/β triplet filtering.

Does **not** train SimCSE or the Gaussian-decayed GCSE encoder.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
