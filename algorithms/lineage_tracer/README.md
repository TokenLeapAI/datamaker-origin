# lineage_tracer

**Paper:** Tracing the Roots: A Multi-Agent Framework for Uncovering Data Lineage in Post-Training LLMs  
**Authors:** Yu Li, Xiaoran Shang, Qizhi Pei, Yun Zhu, Xin Gao, Honglin Lin, Zhanping Zhong, Zhuoshi Pan, Zheng Liu, Xiaoyang Wang, Conghui He, Dahua Lin, Feng Zhao, Lijun Wu  
**Venue:** ACL 2026  
**Project page:** [https://arena.opendatalab.org.cn/data-lineage/website/index.html](https://arena.opendatalab.org.cn/data-lineage/website/index.html)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s lineage reconstruction and provenance-based sampling path. Given dataset documentation plus instruction samples, it validates candidate datasets, traces upstream sources with an LLM, builds a lineage graph, samples instructions from selected leaf sources, and applies length / language / exact-Q / n-gram near-duplicate filters.

Stages:

1. **Load** — `datasets.jsonl` and `samples.jsonl`; snapshots to `loaded_datasets.jsonl` and `loaded_samples.jsonl`.
2. **Candidate validation** — drop duplicate ids, unavailable rows, and datasets with `release_date` year before `min_year` (paper: after 2020). Survivors go to `validated.jsonl`; rejects go to `rejected.jsonl`.
3. **Clean documentation** — strip fenced code blocks and HTML, then collapse whitespace → `cleaned_docs.jsonl`.
4. **Trace, aggregate, expand** — prompt `prompts/trace.md` per queued dataset. Keep sources with `confidence >= confidence_threshold`. Skip sources that look like model names and are not already in the catalog. Drop anachronistic edges whose source year is after the target year. Canonicalize a few aliases (`Stanford Alpaca` → `tatsu-lab/alpaca`, `GSM8K` → `openai/gsm8k`). Recursively enqueue new sources up to `max_depth`.
5. **Graph export** — `nodes.jsonl` (with `in_degree`, `out_degree`, `leaf`) and `edges.jsonl`.
6. **Provenance leaf sampling + filters** — keep leaves with `out_degree > 0`, domain in `{General, Math, Code, Science}`, and `format != non-qa`. Sample matching instruction rows, then drop short/long text, non-English-ish text, exact `(instruction, input)` duplicates, and n-gram Jaccard near-duplicates.

It does **not** crawl HuggingFace, GitHub, blogs, or arXiv; dispatch sourcing / extracting / aggregation agents; run MinHash with 128 permutations; compute Vendi scores; or train an SFT model.

## Example walkthrough (one seed dataset, one kept instruction)

Real `quick.yaml` smoke run (`run-20261222-094123`). LLM traces can vary across runs.

### 1. Load inputs

```json
{
  "id": "org/toy-sft-mix",
  "name": "Toy SFT Mix",
  "release_date": "2024-03",
  "domain": "General",
  "available": true,
  "docs": "Toy SFT Mix aggregates Stanford Alpaca and GSM8K. Evaluation uses MMLU only. ```python\nprint('ignore')\n```"
}
```

The fixture has five datasets and seven instruction rows. `legacy/old-qa` is dated 2018; `org/wiki-dump` is marked `format: non-qa`.

### 2. Validation → `validated.jsonl` / `rejected.jsonl`

Four datasets survive. `legacy/old-qa` is rejected with `"reason": "pre-2020"`.

### 3. Clean docs → `cleaned_docs.jsonl`

The Python fence is removed from the toy mix docs:

```json
{
  "id": "org/toy-sft-mix",
  "docs": "Toy SFT Mix aggregates Stanford Alpaca and GSM8K. Evaluation uses MMLU only."
}
```

### 4–5. Trace → `nodes.jsonl` / `edges.jsonl`

The tracer extracted Stanford Alpaca and GSM8K as aggregation sources of the toy mix. After alias canonicalization:

```json
{
  "source": "tatsu-lab/alpaca",
  "target": "org/toy-sft-mix",
  "relation": "aggregation",
  "confidence": 0.95,
  "evidence": "Toy SFT Mix aggregates Stanford Alpaca and GSM8K."
}
```

Alpaca’s docs mention distillation from `text-davinci-003`. That source looks like a model name and is skipped. GSM8K is treated as foundational (`sources: []`). Wiki Dump traces to `Wikipedia`. This run wrote 5 nodes and 3 edges.

### 6. Leaf sampling + filters → `final.jsonl`

Selected leaves: `tatsu-lab/alpaca`, `openai/gsm8k`. `Wikipedia` is skipped (`domain: Other`). Sampled rows: `a1`, `a2`, `a3`, `g1`, `g2`. Filters then drop `a3` (`Hi` / `Hello` is under `min_chars: 12`) and `a2` (same instruction/input as `a1`).

```json
{
  "id": "a1",
  "dataset_id": "tatsu-lab/alpaca",
  "instruction": "Name three primary colors.",
  "input": "",
  "output": "Red, blue, and yellow."
}
```

`run_summary.json`: `"sampled": 5`, `"final": 3`. The mixture row `m1` and wiki row `w1` never enter sampling because their datasets are not selected leaves.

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

From `lineage_tracer/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 dataset fixtures → trace → leaf sample → filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock datasets, 7 instruction rows, flash chat tracer). The paper starts from 83 high-impact textual datasets, reconstructs a 430-node / 971-edge lineage graph, and samples ~570K instructions. To approximate that **documentation tracing + leaf sampling** path (not model training or diversity evals), do the following.

### 1. Prepare seed datasets and instruction dumps

Replace `datasets.jsonl` with post-2020 seed datasets and their README / paper text (schema: `id`, `name`, `release_date`, `domain`, `docs`, optional `available`, `format`). Replace `samples.jsonl` with instruction rows keyed by `dataset_id`. Full HuggingFace dumps and the 83-dataset seed list are not shipped here.

### 2. Raise tracing coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seed datasets | 83 high-impact textual sets | 5 mock rows |
| documentation | HF README + GitHub + blogs + arXiv | local `docs` field |
| tracer | GPT-5.1 tracing agent | `qwen/qwen3.5-flash-02-23` |
| time filter | after 2020 | `min_year: 2020` |
| confidence | low-confidence edges to human review | drop below `0.6` |
| near-dup | MinHash, 128 perms, n-gram 8, threshold 0.7 | exact n-gram Jaccard, `ngram: 8`, `jaccard_threshold: 0.7` |
| `max_depth` | recursive upstream expansion | `3` |

Raise `max_depth` if seed docs cite deeper parents. Point `model` at a strong tracer comparable to the paper’s GPT-5.1 setup.

### 3. Prefer retrieved documentation

This stand-in only reads the local `docs` field. For a closer match, fetch HuggingFace READMEs and paper text yourself, then write the cleaned text into `docs`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- HuggingFace API availability checks and alias resolution
- Multi-agent sourcing / extracting / aggregation over GitHub, blogs, and arXiv
- Human review of low-confidence lineage edges
- Vendi Score / Centroid Distance diversity evals
- Contamination analysis against Omni-MATH, TheoremQA, LiveCodeBench, TruthfulQA, SciBench
- SFT training on the sampled 570K instructions

Also known stand-ins vs the paper: local docs instead of live crawls; n-gram Jaccard instead of MinHash-128; model-name sources skipped rather than resolved through a sourcing agent; leaf sampling restricted to General / Math / Code / Science QA formats.
