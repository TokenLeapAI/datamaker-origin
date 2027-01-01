# mdcure

**Paper:** MDCure: A Scalable Pipeline for Multi-Document Instruction-Following  
**Authors:** Gabrielle Kaili-May Liu, Bowen Shi, Avi Caciularu, Idan Szpektor, Arman Cohan (Yale University / Google Research)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/yale-nlp/MDCure](https://github.com/yale-nlp/MDCure)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s MDCure generation and filtering path. Given clusters of related articles, it picks a cross-document snippet pair, generates instruction-answer candidates with general and style-specific templates, parses and filters those candidates, scores six quality criteria, and keeps the top `keep_top` rows.

Stages:

1. **Load clusters** — `clusters.jsonl` with `cluster_id` and `articles`.
2. **Snippet pairs** — split articles into sentences. Among cross-document sentence pairs with more than 10 words and bag-of-words cosine `< 0.7`, keep the highest-scoring pair. If none qualify, fall back to the first sentence of the first two articles. Attach a ±3 sentence context window.
3. **Generate** — for each pair and each configured template, fill the matching prompt. Template `style` also samples characteristic, type, style, and answer-length options. Smoke templates are `A`, `B`, `E`, `G`, and `style`.
4. **Parse** — extract instruction and answer. Templates `A`–`F` append a length direction if it is missing. Drop a row if either field is empty or contains the word `snippet`.
5. **Score** — prompt `prompts/score.txt` for Relevance, Coherence & Factuality, Creativity, Context Integration, Inter-Document Relationships, and Complexity. Weighted score uses `1/9` for the first three criteria and `2/9` for the last three.
6. **Select and export** — sort by weighted score and keep the first `keep_top` rows → `final.jsonl`.

It does **not** train MDCureRM, run PPO, or instruction-tune models.

## Example walkthrough (cluster `c1`)

Real `quick.yaml` smoke run (`run-20261224-142658`). Generated instructions and scores can vary across runs.

### 1–2. Load clusters and snippet pairs

The fixture has two clusters. `c1` is a harbor flood-barrier pair. The selected snippets were “The city opened a new flood barrier along the east harbor on Monday.” and “The market association asked the city to pair the barrier with faster drainage pumps on Pier 4.” (`align_score` `0.4845`).

### 3–5. Generate, parse, score

Two pairs × five templates produced 10 candidates. All 10 parsed. One style-template row scored `[5, 5, 4, 5, 5, 4]` with weighted score `≈ 4.667`.

### 6. Keep top 3 → `final.jsonl`

```json
{
  "id": "g5",
  "cluster_id": "c1",
  "prompt_num": "style",
  "instruction": "Did the flood barrier alone fully resolve the harbor merchants' specific infrastructure concerns regarding Pier 4?",
  "answer": "No, because while the new barrier addresses storm surges, merchants explicitly requested additional faster drainage pumps on Pier 4 ...",
  "six_scores": [5.0, 5.0, 4.0, 5.0, 5.0, 4.0],
  "score": 4.666666666666667
}
```

The other kept rows on this run were `g4` (template `G`) and `g1` (template `A`, with the appended “Answer briefly in 1-2 sentences.” direction). `keep_top` is global, so all three kept rows came from `c1`.

`run_summary.json`: `"clusters": 2`, `"pairs": 2`, `"generated": 10`, `"parsed": 10`, `"scored": 10`, `"final": 3`, `"keep_top": 3`.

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

From `mdcure/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 clusters → snippet pairs → 5 templates → keep top 3)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 mock clusters, 5 templates, `keep_top: 3`, flash chat generator / scorer). The paper builds 12K / 36K / 72K MDCure sets from NewSHead clusters and filters with MDCureRM. To approximate that **instruction-synthesis** path (not reward-model training), do the following.

### 1. Prepare related-article clusters

Replace `clusters.jsonl` with clusters of topically related documents. Official code is at [yale-nlp/MDCure](https://github.com/yale-nlp/MDCure). NewSHead dumps are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `clusters` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| clusters | NewSHead related-article sets | 2 mock clusters |
| templates | general `A`–`N` plus style-specific; often 1:3 general:style | `A`, `B`, `E`, `G`, `style` |
| scorer | MDCureRM | LLM six-criterion judge |
| keep | top scored subset for 12K–72K | `keep_top: 3` |
| generator | paper generator LLM | `qwen/qwen3.5-flash-02-23` |

Add the remaining templates `C`, `D`, `F`, `H`–`N` and raise `keep_top`. Point `model` at a strong generator.

### 3. Prefer MDCureRM

This stand-in scores with a prompted LLM. Paper filtering uses the trained MDCureRM.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- NewSHead clustering at paper scale
- MDCureRM training
- PPO policy improvement
- SFT of the target instruction model

Also known stand-ins vs the paper: lexical snippet alignment; prompted six-criterion scoring; a five-template smoke subset.
