# AgentTrek (`agent_trek`)

Minimal quick-run of tutorial→trajectory synthesis from
[AgentTrek](https://arxiv.org/abs/2412.09605) (Xu et al., ICLR 2025).

Pipeline: rule pre-filter → LLM tutorial label → standardize → **LLM-simulated** guided replay → evaluator filter.

Does **not** run BrowserGym, capture screenshots, train FastText on RedPajama, or fine-tune Qwen agents.

See [data_docs/](data_docs/README.md).

## Prerequisites

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
