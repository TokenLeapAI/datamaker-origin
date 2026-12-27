# omniodata

**Paper:** OmniOData: Unleashing Small Language Models for OData Query Generation with Synthetic Data and Reinforcement Learning  
**Authors:** Tao Bai, Zhaochen Li, Hongxin Shao, Daniel Dahlmeier (SAP)  
**Venue:** ACL 2026 (Industry Track)  
**GitHub:** none (the paper says code and data will be released; no public URL is listed)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **OmniOData SYNODATA synthesis** path. Given flat web tables, it builds mock OData services, synthesizes complexity-tiered queries, executes them on an in-process OData stand-in, writes multi-style questions, keeps the centroid question, and retains CoT traces whose extracted query matches the gold execution result.

Stages:

1. **Load** — `tables.jsonl`; snapshot to `loaded.jsonl`.
2. **OData service creation** — `lib/schema.py` infers types, adds `CreatedDate` / `ModifiedBy` / `Rating`, and builds category and history entities plus navigations → `services.jsonl`.
3. **Structural query synthesis** — for each service, prompt `prompts/query.md` for the first `queries_per_service` complexity tiers (`Atomic`, `Composite`, `Extended`, `Reasoning-Intensive`) → `queries_raw.jsonl`.
4. **Service-query alignment** — `lib/odata.py` executes each query. Failed queries get up to `align_retries` critic repairs (`prompts/critic.md`). Keep successful executions → `aligned.jsonl`; otherwise `align_dropped.jsonl`.
5. **Stylized questions** — sample `question_styles` of nine styles, prompt `prompts/question.md` at `question_temperature`, then pick the bag-of-words centroid question → `questions.jsonl`.
6. **CoT + execution vote** — sample `cot_samples` traces at temperature `0.7`. Extract `<answer>` or an OData path, execute it, and keep a trace only when the majority normalized result equals the gold result. The last service is labeled `eval`; earlier services are `train` → `cot_raw.jsonl` and `final.jsonl`.

It does **not** deploy containerized OData v4 mock servers, train OmniOData-R1, or evaluate REALODATA.

## Example walkthrough (one Safety-products query)

Real `quick.yaml` smoke run (`run-20261223-231310`). Queries, questions, and CoT traces can vary across runs.

### 1. Load inputs

```json
{
  "id": "svc-products",
  "table_name": "Products",
  "domain_hint": "logistics",
  "columns": ["Id", "Name", "Price", "Category"],
  "rows": [
    {"Id": 1, "Name": "Nitrile gloves", "Price": 12.5, "Category": "Safety"}
  ]
}
```

The fixture has three tables: Products, Orders, and Patients.

### 2–4. Service, query, alignment → `aligned.jsonl`

`svc-products` became a logistics service with `Products`, `ProductsCategories`, and `ProductsHistory`. All 12 generated queries executed, so `align_dropped.jsonl` was empty. The Atomic query:

```json
{
  "service_id": "svc-products",
  "complexity": "Atomic",
  "query": "/Products?$filter=Category eq 'Safety'&$select=Id,Name,Price"
}
```

Execution returned the two Safety rows (`Nitrile gloves`, `Safety goggles`).

### 5–6. Question, CoT vote → `final.jsonl`

Three style candidates were written. The centroid pick was the Imperative question. Both CoT samples matched the gold result. `svc-patients` rows were labeled `eval`. One kept record:

```json
{
  "id": "synodata-1",
  "service_id": "svc-products",
  "split": "train",
  "complexity": "Atomic",
  "style": "Imperative",
  "question": "List the ID, name, and price of all products in the Safety category.",
  "query": "/Products?$filter=Category eq 'Safety'&$select=Id,Name,Price"
}
```

`run_summary.json`: `"loaded": 3`, `"services": 3`, `"queries_raw": 12`, `"aligned": 12`, `"questions": 12`, `"final": 12`.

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

From `omniodata/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 tables → services → 4 complexity tiers → alignment → questions → CoT vote)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock tables, 4 queries per service, 3 question styles, 2 CoT samples, flash chat generator). The paper synthesizes 110K+ execution-validated samples across 682 services with GPT-4o and SentenceTransformer centroid selection. To approximate that **data-synthesis** path (not OmniOData-R1 training), do the following.

### 1. Prepare source tables

Replace `tables.jsonl` with flat table rows (`id`, `table_name`, `columns`, `rows`, optional `domain_hint`). Full web-table dumps and SYNODATA are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `tables` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| tables | open-domain web tables | 3 mock tables |
| generator / critic | GPT-4o | `qwen/qwen3.5-flash-02-23` |
| `queries_per_service` | 4 complexity tiers | `4` |
| `question_styles` | 3–5 of 9 styles | `3` |
| centroid | all-mpnet-base-v2 | bag-of-words cosine |
| `cot_samples` | 5 | `2` |
| execution | containerized OData v4 | in-process `lib/odata.py` |

Raise `question_styles` and `cot_samples`. Point `model` at a strong structured-query endpoint.

### 3. Prefer a real OData server

This stand-in executes a subset of `$filter`, `$select`, `$expand`, `$top`, and `$apply`. Paper alignment uses mock OData v4 servers and diagnostic logs.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Containerized OData v4 deployment
- 682-service / 110K SYNODATA synthesis
- OmniOData-R1 SFT and GRPO
- SYNODATA-EVAL and REALODATA benchmarks

Also known stand-ins vs the paper: flash chat for every LLM role; bag-of-words centroid instead of SentenceTransformer; an in-process query interpreter instead of mock servers; the last fixture service as the eval split.
