# InfoSeek (infoseek)

Minimal quick-run reimplementation of the **data curation / synthesis** pipeline from
[Open Data Synthesis for Deep Research](https://arxiv.org/abs/2509.00375) (Xia et al., ICLR 2026),
based on [VectorSpaceLab/InfoSeek](https://github.com/VectorSpaceLab/InfoSeek)
`data_construction/` (not SFT/RL training).

From a tiny Wikipedia-style page fixture, this project:

1. Indexes pages by URL-encoded title (`href`)
2. Runs Planner + Browser agents to build a Research Tree (HCSP; Actions 1–4)
3. Filters by hop count
4. Applies paper §3.5 Difficulty + Verifiability checks (`judge_model`)
5. Emits research trees and QA pairs

It does **not** train InfoSeeker, download a full Wikipedia dump, or run GRPO/SFT.


## Supported tasks

- Multi-hop research-tree synthesis from hyperlinked wiki pages
- Difficulty / verifiability filtered QA pairs for deep-research training data

## Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/) API key (read by `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)`)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

Keys may also live in `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)/.env`.

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

All settings live in `io_data/config/quick.yaml`. Paths are resolved relative to the config file unless absolute. See [data_docs/config_doc.md](data_docs/config_doc.md).

| Key | Paper / upstream | Quick |
|-----|------------------|-------|
| tasks | 16000 | `max_items: 2` |
| max planner iters | 5 | 5 |
| hop filter | ≥2 | `min_hops: 2` |
| page truncate | 1024 tokens | `page_max_chars: 2500` |
| synthesis model | deepseek-chat | `qwen/qwen3.5-flash-02-23` |
| difficulty judge | Qwen2.5-32B-Inst | `judge_model: deepseek/deepseek-v4-flash` |
| verifiability judge | Gemini 2.5 Flash | same `judge_model` |
| distractors | unspecified | `num_distractors: 2` |
| workers | 100 | 1 |

CLI flags:

- **`--print-llm-io`** — dump full LLM I/O to stdout and the run log (**off by default**)

## Input / output

**Input:** `io_data/input_data/wiki_pages.jsonl` with `title`, `text` (wiki-style `<a href="EncodedTitle">…</a>` links), optional `url`.

**Output:** a new `io_data/output_data/run-<timestamp>/` per run containing `trees.jsonl`, `qa.jsonl`, `rejected.jsonl`, `run_summary.json`, and `run.log`.

## Error handling

- Individual tree construction / judge failures are logged; other roots continue.
- Exit code 1 if no QA pairs remain after filters.
