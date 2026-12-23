# infoseek

**Paper:** Open Data Synthesis for Deep Research  
**Authors:** Ziyi Xia, Kun Luo, Hongjin Qian, Zheng Liu (BAAI)  
**arXiv:** [https://arxiv.org/abs/2509.00375](https://arxiv.org/abs/2509.00375)  
**GitHub:** [https://github.com/VectorSpaceLab/InfoSeek](https://github.com/VectorSpaceLab/InfoSeek) (`data_construction/`; this package covers synthesis, not SFT/RL)

## Pipeline description

This project implements a smoke-scale stand-in of the paper’s **InfoSeek** research-tree synthesis recipe. Given hyperlinked Wikipedia-style pages, it indexes pages by URL-encoded title, runs Planner + Browser agents to build a Research Tree (HCSP; Actions 1–4), filters by hop count, applies a quality judge, and writes trees plus QA pairs.

Stages:

1. **Load + index** — `wiki_pages.jsonl` (`title`, `text`, optional `url`). Href keys are `urllib.parse.quote(title, safe="")`. Roots come from `root_titles`, capped by `max_items`.
2. **Research Tree construction** — up to `max_iters` Planner / Browser rounds. Planner returns `\Actionboxed{Action N}` and `\Entityboxed{...}`. Browser returns `\tree_boxed{...}` and `\href_boxed{...}`. Construction aborts on Quit, missing pages, short linked pages, or parse failure.
3. **Hop filter** — keep trees whose `hop_num` (count of recorded expansion states) is at least `min_hops`.
4. **Quality check** — LLM judge on the root question; keep only `Decision: Pass`.
5. **Emit** — `trees.jsonl` and `qa.jsonl`; failures go to `rejected.jsonl`.

It does **not** train InfoSeeker, download a full Wikipedia dump, or run GRPO / SFT. The smoke quality prompt is a single Pass/Fail judge (the paper describes separate difficulty and verifiability checks). `quick.yaml` has no `judge_model` or `num_distractors` keys; quality uses the same `model` as Planner / Browser.

## Example walkthrough (one root page)

Below is one real path from `quick.yaml` for root `Russet sparrow`. Planner / Browser questions and trees can vary across runs.

### 1. Load inputs

```json
{
  "title": "Russet sparrow",
  "url": "https://en.wikipedia.org/wiki/Russet_sparrow",
  "text": "The russet sparrow (Passer rutilans), also called the cinnamon sparrow, is a passerine bird of the sparrow family Passeridae. This bird is found in eastern Asia. The English ornithologist <a href=\"John%20Gould\">John Gould</a> described a specimen of the russet sparrow collected in the Himalayas at a meeting of the Zoological Society of London. It has three recognised subspecies. Its body length is generally no more than 6 inches (about 14–15 cm). The species belongs to the group of <a href=\"Old%20World%20sparrow\">Old World sparrow</a> taxa and is sometimes compared with related sparrows in the same genus."
}
```

`quick.yaml` starts from roots `Russet sparrow` and `Scheutzian calculation engine` (`max_items: 2`). The fixture has 8 hyperlinked pages.

### 2–4. Tree, hops, quality → `trees.jsonl` / `qa.jsonl`

This run expanded `Russet sparrow` through John Gould → Elizabeth Gould → Russet sparrow (`hop_num: 3`) and the quality judge passed:

```json
{
  "question": "What is a species of bird that was described by John Gould, whose wife Elizabeth Gould documented?",
  "answer": "Russet sparrow",
  "hop_num": 3,
  "root_entity": "Russet sparrow",
  "root_title": "Russet sparrow"
}
```

The kept tree’s `root` starts:

```json
{
  "id": "A",
  "entity": "Russet sparrow",
  "href": "Russet%20sparrow",
  "question": "What is a species of bird that was described by John Gould, whose wife Elizabeth Gould documented?",
  "claims": [{"target_id": "B", "claim": "A was described by B"}],
  "children": [
    {
      "id": "B",
      "entity": "John Gould",
      "href": "John%20Gould",
      "claims": [{"target_id": "C", "claim": "C is the wife of B"}]
    }
  ]
}
```

The same smoke run also kept the second root:

```json
{
  "question": "What is an early calculating device based on difference-engine principles that was developed by a Swedish lawyer whose spouse was a published mathematician?",
  "answer": "Scheutzian calculation engine",
  "hop_num": 2,
  "root_entity": "Scheutzian calculation engine",
  "root_title": "Scheutzian calculation engine"
}
```

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `infoseek/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 wiki pages, 2 roots, min_hops 2)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Individual tree construction / judge failures are logged; other roots continue. Exit code 1 if no QA pairs remain, or if any quality-call generation failure occurred.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock wiki pages, 2 roots, flash chat model). The paper synthesizes on the order of 16k research tasks from Wikipedia-style pages, with separate difficulty and verifiability judges. To approximate that **synthesis** path (not InfoSeeker training), do the following.

### 1. Prepare a linked wiki dump

Replace `wiki_pages.jsonl` with pages that carry `title` and `text`, including `<a href="URLEncodedTitle">` links. Full Wikipedia dumps are not shipped here.

### 2. Raise synthesis knobs

Create a new YAML (copy `quick.yaml`) and point `wiki_pages` at the full dump. Paper / upstream settings vs sample defaults (paper-scale numbers below are taken from the previous package README):

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| tasks | 16000 | `max_items: 2` |
| max planner iters | 5 | `max_iters: 5` |
| hop filter | ≥2 | `min_hops: 2` |
| page truncate | 1024 tokens | `page_max_chars: 2500` |
| synthesis model | deepseek-chat | `qwen/qwen3.5-flash-02-23` |
| difficulty judge | Qwen2.5-32B-Inst | same `model` (no `judge_model` key) |
| verifiability judge | Gemini 2.5 Flash | same `model` (single quality prompt) |
| workers | 100 | `1` (accepted; run is serial) |

Raise `max_items` and token limits; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- InfoSeeker SFT / GRPO training
- Full Wikipedia download and search-engine tooling
- Separate difficulty vs verifiability judge models
- Distractor construction (`num_distractors` is not a config key here)

Also known stand-ins vs the paper: tiny linked fixture; one quality prompt; char truncation instead of a 1024-token page cap.
