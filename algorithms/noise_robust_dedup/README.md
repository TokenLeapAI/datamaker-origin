# Noise-Robust Dedup (`noise_robust_dedup`)

Minimal stand-in of **noise-robust neural de-duplication** from
[Noise-Robust De-Duplication at Scale](https://arxiv.org/abs/2210.04261).

BoW bi-encoder candidates → LLM cross-encoder re-rank → union-find clusters → keep one.

Does **not** train S-BERT/RoBERTa, run FAISS at 10M scale, or build NEWS-COPY labels.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
