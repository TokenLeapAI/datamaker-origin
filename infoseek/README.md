# InfoSeek

**Paper:** Open Data Synthesis for Deep Research  
**Authors:** Ziyi Xia, Kun Luo, Hongjin Qian, Zheng Liu (BAAI)  
**arXiv:** [https://arxiv.org/abs/2509.00375](https://arxiv.org/abs/2509.00375)  
**GitHub:** [https://github.com/VectorSpaceLab/InfoSeek](https://github.com/VectorSpaceLab/InfoSeek)

## Pipeline description

This project implements the paper’s **InfoSeek** data-generation recipe. A Planner/Browser dual-agent loop builds Research Trees (HCSPs) from Wikipedia-style pages via Actions 1–4, then applies an LLM Pass/Fail quality filter and emits trees + QA pairs.

Stages:

1. **Load wiki fixture** — pages with hyperlinked text; URL-encoded title index.
2. **Action 1 init** — sample root entity and create first hop.
3. **Action 2 / 3 expand** — blur with constraints or deepen via hyperlinks.
4. **Action 4 terminate** — stop when complexity is enough (or Quit on low quality).
5. **Hop filter** — keep trees with `hop_num >= min_hops`.
6. **Quality filter** — LLM Pass/Fail on the synthesized question.
7. **Emit** — `trees.jsonl` + `qa.jsonl`.

## Example walkthrough

Root `Russet sparrow` → Browser links to `John Gould` → expands to `Elizabeth Gould` / subspecies constraints → multi-hop question whose answer is the root entity → quality Pass → QA JSONL row.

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

## Full paper-scale pipeline

To approach the paper’s scale you still need: full Wikipedia dump indexing, larger max_iters/hops, DeepSeek/GPT-class generators, Qwen2.5-32B difficulty filtering, Gemini-with-distractors verifiability, SFT trajectory reject-sampling, and InfoSeeker SFT/RL training outside this repo.
