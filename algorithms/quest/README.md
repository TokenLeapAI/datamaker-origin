# QUEST (`quest`)

Query-centric long-context data synthesis (Gao et al., arXiv:2405.19846).

doc2query → keywords → inverted index → concatenated packs (oversample rare keys).

See [data_docs/](data_docs/README.md).

```bash
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
