# mimg

**Paper:** What are the Essential Factors in Crafting Effective Long Context Multi-Hop Instruction Datasets? Insights and Best Practices  
**Authors:** Zhi Chen, Qiguang Chen, Libo Qin, Qipeng Guo, Haijun Lv, Yicheng Zou, Hang Yan, Kai Chen, Dahua Lin (Shanghai AI Laboratory / HIT / Central South University)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/WowCZ/LongMIT](https://github.com/WowCZ/LongMIT)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s MIMG / LongMIT multi-hop instruction synthesis path. Given short documents, it builds a lexical kNN graph, extracts single-hop questions, filters referential items, answers and verifies them, samples intra- and inter-document pairs, merges those pairs into multi-hop questions, and keeps items that pass the score threshold.

Stages:

1. **Load inputs** — `documents.jsonl` (`id`, `content`).
2. **Embed, graph, aggregate** — bag-of-words vectors, kNN with `knn_k`, and a greedy path of up to 3 documents from each of the first two docs. Aggregation is logged; later extraction still runs on individual documents.
3. **Extract single-hop questions** — prompt `prompts/extract.txt` with `max_questions` (sample `2`).
4. **Referential filter** — prompt `prompts/filter_ref.txt`. Keep a question only when the parsed referential score is `0`.
5. **Answer and simplify** — prompt `prompts/answer.txt`, then `prompts/simplify.txt` for a short answer.
6. **Verify single-hop** — prompt `prompts/verify.txt`. Keep a row when the parsed 0–10 score is `≥ verify_threshold` (sample `8.5`).
7. **Sample pairs** — if a document has at least two verified questions, pair the first two as `intra_doc`. Also add one `inter_doc` pair from the first verified question to the most similar question from a different document.
8. **Merge multi-hop** — prompt `prompts/merge.txt`. Skip a pair if the JSON merge cannot be parsed.
9. **Verify multi-hop and export** — re-verify against the concatenated source passages. Keep scores `≥ verify_threshold` and wrap a passage-grounded prompt. If nothing multi-hop survives, export one verified single-hop fallback.

It does **not** download the nine-domain LongMIT corpus, run BGE retrieval, or train long-context models.

## Example walkthrough (document `d1`)

Real `quick.yaml` smoke run (`run-20261224-142421`). Extracted questions and merges can vary across runs.

### 1. Load inputs

The fixture has four Northwind Labs paragraphs.

```json
{
  "id": "d1",
  "content": "Ada Chen founded Northwind Labs in Seattle in 2014. The lab built a river-sensor network that measured nitrate levels every hour. In 2018 the team released the public dataset RiverPulse, which covered 42 monitoring stations."
}
```

### 2–6. Graph, extract, filter, answer, verify

On this run, extraction produced 6 questions from `d1`–`d3`. `d4` produced no parsed questions. `d1` questions were “Who founded Northwind Labs in Seattle in 2014?” and “How many monitoring stations were covered by the RiverPulse dataset released in 2018?” All 6 passed the referential filter and the `8.5` verifier.

### 7–9. Sample, merge, keep → `final.jsonl`

The run wrote 4 pairs and kept 4 multi-hop rows. One intra-document merge from `d1`:

```json
{
  "id": "m1",
  "type": "intra_doc",
  "question": "Did Ada Chen found Northwind Labs in Seattle before the RiverPulse dataset was released, and how many monitoring stations did that dataset cover?",
  "answer": "Yes, Ada Chen founded Northwind Labs in Seattle in 2014, which is before the RiverPulse dataset was released in 2018. The RiverPulse dataset covered 42 monitoring stations.",
  "docs": ["d1"],
  "hops": 2,
  "score": 10.0
}
```

The inter-document row `m4` asked whether Ada Chen founded Northwind Labs before the Portland office opened, using passages `d1` and `d3`.

`run_summary.json`: `"docs": 4`, `"raw_questions": 6`, `"filtered": 6`, `"verified_singlehop": 6`, `"pairs": 4`, `"merged": 4`, `"final": 4`.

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

From `mimg/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 docs → single-hop QA → pair merge → verified multi-hop rows)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock documents, `knn_k: 2`, `max_questions: 2`, flash chat agents). The paper builds LongMIT from a nine-domain bilingual corpus with BGE retrieval. To approximate that **instruction-synthesis** path (not training), do the following.

### 1. Prepare documents

Replace `documents.jsonl` with domain documents (`id`, `content`). Official code is at [WowCZ/LongMIT](https://github.com/WowCZ/LongMIT). Full LongMIT source corpora are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | Books, papers, finance, law, medicine, web, … | 4 mock docs |
| retrieval | BGE-en / BGE-zh, 10 neighbors | bag-of-words kNN, `knn_k: 2` |
| path length | up to 20 | aggregation cap 3, first 2 starts |
| questions per chunk | up to 3 | `max_questions: 2` |
| verify threshold | 8.5 | `8.5` |
| agents | QVA / SQGA / MQS / MQMA | one flash chat model |

Raise `knn_k` and `max_questions`. Point `model` at a strong generator. The current aggregator only walks the first two documents.

### 3. Prefer BGE retrieval

This stand-in uses lexical cosine similarity.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Nine-domain bilingual corpus collection
- BGE embedding retrieval
- LongMIT dataset release
- Long-context instruction tuning and evals

Also known stand-ins vs the paper: lexical graph; aggregation logged separately from question extraction; one inter-document pair; flash chat agents.
