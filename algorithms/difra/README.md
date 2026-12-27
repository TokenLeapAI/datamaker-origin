# difra

**Paper:** DiFRa: A Unified Framework for Harmonizing Semantic Diversity and Factual Consistency in Question-Answer Generation  
**Authors:** Zhenqin Li, Shengyong Ding, Shuangyin Li (South China Normal University / City University of Macau)  
**Venue:** ACL 2026 (Findings)  
**GitHub:** [https://github.com/zqinli/DiFRa](https://github.com/zqinli/DiFRa)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **DiFRa QA synthesis** path. Given source contexts, it extracts topics and keywords, diversifies concepts with an LLM, builds and refines a knowledge graph, generates QA pairs, and keeps answers that overlap the context and pass an LLM fact check.

Stages:

1. **Load contexts** — `contexts.jsonl`. Keep rows with at least 20 words, then take the first 3 → `contexts.jsonl`.
2. **Concept construction** — count corpus tokens, then extract `top_topics` topics, `top_keywords` keywords, and the first three bigrams → `concepts.jsonl`.
3. **Concept diversification** — prompt `prompts/diversify.md`. Keep phrases that share a content token with the context; if fewer than three remain, pad with original concepts → `diffused_concepts.jsonl`.
4. **Knowledge graph construction** — prompt `prompts/extract_kg.md` and keep `(h, r, t)` triples → `kg_raw.jsonl`.
5. **Knowledge graph refinement** — prompt `prompts/refine_kg.md`. If the refined list is empty, reuse the raw triples → `kg_refined.jsonl`.
6. **QA generation** — prompt `prompts/generate_qa.md` for `n_qa` pairs conditioned on context, diversified concepts, and refined triples. `n_qa` is a prompt request; the runner does not pad or truncate the returned list → `qa_raw.jsonl`.
7. **Factual filter** — keep a pair only if answer tokens overlap the context (`≥ 0.34`) or the answer is a substring, every number in the answer appears in the context, the question has at least four words, and `prompts/fact_check.md` returns boolean `consistent: true`. Questions shorter than four words skip the fact check and are dropped. Final ids keep the original 1-based index, so a dropped pair leaves a gap → `filter_decisions.jsonl` and `final.jsonl`.

It does **not** train the diffusion network, inject embeddings into a frozen LLM, or compute SeFa.

## Example walkthrough (one Harbor City library context)

Real `quick.yaml` smoke run (`run-20261224-173332`). Concepts, triples, and generated QA can vary across runs.

### 1. Load inputs

```json
{
  "id": "ctx-1",
  "context": "In 2019, Harbor City opened the North Wharf library after a three-year renovation. The renovation cost 4.2 million dollars and added a children's reading room on the second floor. Mayor Elena Ruiz attended the opening and said the library would stay open until 9 pm on weekdays. Local historians noted that the original building had been a customs house in 1884."
}
```

The fixture has three contexts: a library opening, a river flood, and an oak-planting project. All three were kept.

### 2–5. Concepts and KG → `kg_refined.jsonl`

`ctx-1` topics included `library`, `renovation`, and `harbor`. Diversification produced phrases such as `public library` and `building renovation`. The raw graph had 11 triples; refinement kept 10, including `(Harbor City, opened, North Wharf library)`.

### 6–7. Generate and filter → `final.jsonl`

Six QA pairs were generated. Five passed the factual filter. The dropped `ctx-3` item was token-supported, but the fact checker marked it inconsistent: the question asked about watering from September onward, while the context says watering continued until September. One kept record:

```json
{
  "id": "ctx-1-qa-1",
  "context_id": "ctx-1",
  "question": "How did the 2019 renovation of the Harbor City North Wharf library transform the historic customs house building into a modern public facility, and what specific new amenities were introduced?",
  "answer": "In 2019, after a three-year renovation costing $4.2 million, the original 1884 customs house in the harbor area was transformed into the North Wharf library. ..."
}
```

`run_summary.json`: `"contexts": 3`, `"qa_raw": 6`, `"final": 5`.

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

From `difra/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 contexts → concepts → KG → 2 QA pairs each → factual filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock contexts, `n_qa: 2`, flash chat diversifier / KG / generator / checker). The paper generates 10 QA pairs per DROP / SQuAD context with concept diffusion and DCAM injection into a frozen Llama or Mistral model. To approximate that **QA-generation** path (not diffusion training), do the following.

### 1. Prepare contexts

Replace `contexts.jsonl` with source rows (`id`, `context`). Full DROP / SQuAD dumps are not shipped here. Official code is at [zqinli/DiFRa](https://github.com/zqinli/DiFRa). The runner currently keeps at most three contexts even if the file is longer.

### 2. Raise QA coverage

Create a new YAML (copy `quick.yaml`) and point `contexts` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| contexts | DROP / SQuAD | 3 mock contexts |
| concepts | topic model + keywords | token counts and bigrams |
| diversification | conditional diffusion | LLM phrase rewrite |
| KG | GPT-4o extract + refine | `qwen/qwen3.5-flash-02-23` |
| generator | frozen Llama3.1-8B / Mistral-7B + DCAM | same flash chat model |
| `n_qa` | 10 | `2` |
| generation constraints | KG-conditioned QA during generation | token overlap, number check, and LLM `consistent` after generation |
| eval | SeFa / LLM judge | keep / drop filter only |

Raise `n_qa`. Point `model` at a strong generator. To process more than three contexts, wrap or edit the runner cap.

### 3. Prefer diffusion + DCAM

This stand-in prompts an LLM with diversified phrases and triples. Paper DiFRa samples concept embeddings and injects them into a frozen LLM.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Diffusion-model training
- DCAM embedding injection
- SeFa evaluation
- DROP / SQuAD benchmark generation at paper scale

Also known stand-ins vs the paper: lexical concept extraction; LLM diversification instead of diffusion; prompt-conditioned QA instead of embedding injection; a hard cap of three contexts; `seed` is loaded but unused.
