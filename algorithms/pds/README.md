# PDS (`pds`)

Minimal quick-run of **PMP-based data selection** from
[Data Selection via Optimal Control for Language Models](https://arxiv.org/abs/2410.07064) (Gu et al., ICLR 2025).

Proxy LLM scores (stand-in for PMP-Solver) → BoW ridge scorer → Gumbel-Top-K.

Does **not** train proxy LMs or run full Algorithm 1 on 125B tokens.

See [data_docs/](data_docs/README.md).

## Run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
