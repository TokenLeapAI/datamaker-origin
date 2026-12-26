# cyphersmith

**Paper:** CypherSmith: Transforming Text-to-Cypher Generation for LLMs with Synthetic Data  
**Authors:** Zeyu Zhang, Kexuan Sun, Zheng Tang, Jens Voeckler, Thien Huu Nguyen, Thuy Vu (Amazon AGI / University of Oregon)  
**Venue:** ACL 2026  
**GitHub:** none listed in the paper text

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **CypherSmith** path. Given relational schemas, it samples ontology format / query complexity / question type / temperature, synthesizes ontology–question–reasoning–query tuples, then filters by syntax, ontology alignment, and a token-F1 likelihood proxy.

Stages:

1. **Load** — `schemas.jsonl`; keep the first `n_examples` rows → `loaded_schemas.jsonl`.
2. **Sample controls** — for each schema, sample one of 4 ontology formats, 8 complexity levels, 7 question types, and temperatures `{0.6, 0.7, 0.8, 0.9}` → `sampled_controls.jsonl`.
3. **LLM synthesis** — prompt `prompts/generate.md` at the sampled temperature. Parse JSON `ontology`, `query`, `question`, `reasoning`. Attach the shared task instruction from `prompts/task_instruction.md` → `generated_raw.jsonl`.
4. **Syntax validation** — keep queries with balanced brackets, a `RETURN`, and a `MATCH` / `OPTIONAL MATCH` / `CALL` / `UNWIND` / `WITH` clause → `syntax_kept.jsonl`.
5. **Ontological alignment** — labels, relationship types, and `var.prop` names in the query must appear in the ontology text → `aligned_kept.jsonl`.
6. **Likelihood-style filter** — regenerate the query from full context and from three ablations (drop ontology, question, or reasoning). Score each prediction against the gold query with token F1. Keep the row if `score_full ≥ min(ablation scores)` → `final.jsonl`.

It does **not** download SynSQL-2.5M, execute Cypher against Neo4j, or fine-tune a Text-to-Cypher model.

## Example walkthrough (one library schema)

Real `quick.yaml` smoke run (`run-20261223-181327`). Sampled controls, generations, and F1 scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "lib_catalog",
  "domain": "library",
  "database_schema": "TABLE Author(author_id INT PK, name TEXT, country TEXT);\nTABLE Book(book_id INT PK, title TEXT, year INT, author_id INT FK->Author.author_id);\nTABLE Loan(loan_id INT PK, book_id INT FK->Book.book_id, borrower TEXT, due_date DATE);"
}
```

The fixture has three schemas: library, clinic, and movies.

### 2. Controls → `sampled_controls.jsonl`

`lib_catalog` sampled Python-dict ontology format, two-node traversal, descriptive-goal phrasing, and temperature `0.6`.

### 3–5. Synthesize, parse, filter

All three schemas parsed, passed the regex syntax check, and passed ontology alignment. One library tuple:

```json
{
  "id": "lib_catalog",
  "question": "I want to find the names of authors, the titles of their books, and the due dates for loans made by the borrower named 'Alice'.",
  "query": "MATCH (a:Author)-[:WROTE]->(b:Book)<-[:BORROWED]-(l:Loan)\nWHERE l.borrower = 'Alice'\nRETURN a.name, b.title, l.due_date"
}
```

### 6. Likelihood proxy → `final.jsonl`

`lib_catalog` scored `score_full: 1.0` vs `reduced_min: 0.941`. All three tuples were kept. `run_summary.json`: `"n_schemas": 3`, `"n_parsed": 3`, `"n_syntax_kept": 3`, `"n_aligned_kept": 3`, `"n_final": 3`.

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

From `cyphersmith/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture schemas → ontology/query synthesis → syntax / alignment / F1 filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every tuple is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock schemas, flash chat generator, regex syntax, token-F1 likelihood proxy). The paper converts SynSQL-2.5M schemas with Qwen2.5-32B-Instruct, validates Cypher with the Neo4j library, and filters with generation likelihood after fine-tuning a target LLM. To approximate that **data-generation** path (not SFT or evals), do the following.

### 1. Prepare relational schemas

Replace `schemas.jsonl` with schema rows (`id`, `domain`, `database_schema`). Full SynSQL-2.5M dumps are not shipped here.

### 2. Raise the schema budget

Create a new YAML (copy `quick.yaml`) and point `schemas` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| schemas | SynSQL-2.5M, 16,583 domains | 3 mock schemas, `n_examples: 3` |
| generator | Qwen2.5-32B-Instruct | `qwen/qwen3.5-flash-02-23` |
| ontology formats | Class List / YAML / Python Dict / Neo4j Constraints | same 4 formats, sampled |
| syntax | Neo4j parser | regex stand-in |
| alignment | parse query vs ontology | identifier overlap |
| semantic filter | `P(c\|i,o,q,r)` vs ablated contexts | token F1 regeneration proxy |

Raise `n_examples`. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer real Cypher validation

This stand-in does not execute queries. Paper syntax uses Neo4j; alignment parses entities, properties, and relationships against the ontology.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- SynSQL-2.5M download and 2.5M-scale conversion
- Neo4j syntax validation and query execution
- Target-LLM fine-tuning and likelihood scoring
- Text-to-Cypher instruction tuning and benchmark evals

Also known stand-ins vs the paper: flash chat generation; regex syntax; token F1 instead of model likelihood; three fixture schemas.
