# webr

**Paper:** Instruction-Tuning Data Synthesis from Scratch via Web Reconstruction  
**Authors:** Yuxin Jiang, Yufei Wang, Chuhan Wu, Xinyi Dai, Yan Xu, Weinan Gan, Yasheng Wang, Xin Jiang, Lifeng Shang, Ruiming Tang, Wei Wang (HKUST (GZ), HKUST, Huawei Noah's Ark Lab)  
**arXiv:** [https://arxiv.org/abs/2504.15573](https://arxiv.org/abs/2504.15573)  
**GitHub:** [https://github.com/YJiangcm/WebR](https://github.com/YJiangcm/WebR)

## Pipeline description

This project implements the paper’s **WebR** data-synthesis recipe. Given raw web documents, it synthesizes instruction–response pairs from dual perspectives—**Web as Instruction (WI)** and **Web as Response (WR)**—with persona conditioning, section truncation, WI rewrite / WR rollout+refine, quality filtering, MinHash request dedup, and a WI:WR ≈ 2:1 chat-format JSONL merge.

Stages:

1. **Load web docs** — raw pages (`webpage`; optional `id` / `domain`).
2. **Assign categories** — corpus sixths → `WI_all` / `WI_part` / `WR_all` / `WR_part` (WI:WR = 2:1).
3. **Author / persona** — LLM infers a short author profile from the webpage.
4. **Section truncation** — optionally keep a prefix of `\n\n`-split sections (`uniform` or `gaussian`).
5. **Request synthesis** — WI: rewrite request; WR: latent instruction (persona-conditioned).
6. **Response synthesis** — WI: rewrite webpage under the request; WR: rollout on request alone, then refine with the raw web.
7. **Filter + MinHash** — drop empty/apology pairs; dedup near-duplicate requests per WI/WR pool.
8. **Merge + format** — WI:WR ≈ 2:1 chat messages → `it_pairs.jsonl`.

It does **not** train base LLMs or run instruction-following benchmarks.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `gen_credit_unions` (`WI_all`), through stages 1–8. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load web docs

```json
{
  "id": "gen_credit_unions",
  "domain": "general",
  "webpage": "Credit unions must raise interest rates, says new report\n\nA government-commissioned study concludes that many UK credit unions are not financially sustainable under the current interest-rate cap.\n\nAuthors recommend raising the monthly rate limit from 2% to 3%, and providing additional modernization funding so credit unions can remain a lower-cost alternative to payday lenders."
}
```

### 2. Assign category

With 6 fixture docs, categories are exact sixths. This doc → `WI_all`.

### 3. Author / persona

```text
The author is likely a journalist or financial analyst reporting on UK credit unions, advocating for policy changes to ensure their financial sustainability against payday lenders.
```

### 4. Section truncation

Kept full page (`379→379` chars) under `section_method: uniform`.

### 5. Request synthesis (`wi_all`)

```text
Draft a concise policy brief for UK lawmakers urging the interest cap increase to 3%. Maintain a professional, persuasive tone. Limit output to three sentences: one stating the sustainability crisis, one proposing the rate hike, and one highlighting modernization funding needs.
```

### 6. WI response rewrite

```text
A commissioned government study reveals that the current interest-rate cap is rendering many UK credit unions financially unsustainable and unable to serve vulnerable communities. To restore viability while maintaining a lower-cost alternative to payday lenders, we urge lawmakers to immediately raise the monthly rate limit from 2% to 3%. Furthermore, this adjustment must be paired with targeted modernization funding to ensure these vital institutions can upgrade their infrastructure and continue delivering affordable financial services.
```

### 7–8. Filter, MinHash, merge → `it_pairs.jsonl`

After filter/dedup/merge, WI user content randomly orders webpage↔request. One written pair:

```json
{
  "prompt_id": "web_data_3",
  "instruction": "Credit unions must raise interest rates, says new report\n\nA government-commissioned study concludes that many UK credit unions are not financially sustainable under the current interest-rate cap.\n\nAuthors recommend raising the monthly rate limit from 2% to 3%, and providing additional modernization funding so credit unions can remain a lower-cost alternative to payday lenders.\n\nDraft a concise policy brief for UK lawmakers urging the interest cap increase to 3%. Maintain a professional, persuasive tone. Limit output to three sentences: one stating the sustainability crisis, one proposing the rate hike, and one highlighting modernization funding needs.",
  "response": "A commissioned government study reveals that the current interest-rate cap is rendering many UK credit unions financially unsustainable and unable to serve vulnerable communities. To restore viability while maintaining a lower-cost alternative to payday lenders, we urge lawmakers to immediately raise the monthly rate limit from 2% to 3%. Furthermore, this adjustment must be paired with targeted modernization funding to ensure these vital institutions can upgrade their infrastructure and continue delivering affordable financial services.",
  "category": "WI_all",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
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

From `webr/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 short web docs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, author, ...)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing `prompt_id` values in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short docs, `save_num: 100`, `workers: 1`). The paper synthesizes ~**100k** IT pairs from Common Crawl / OpenWebMath / GitHub at a **70% / 15% / 15%** mix. To approximate that **data-generation** pipeline (not SFT training or IFEval / AlpacaEval / Arena-Hard), do the following.

### 1. Prepare a full web corpus

Paper domain mix:

| Source | Share | Notes |
| --- | --- | --- |
| Common Crawl | 70% | General web pages |
| OpenWebMath | 15% | Math-heavy web text |
| GitHub | 15% | Code-related documents |

Convert each page to the seed JSONL schema (`webpage`, optional `id` / `domain`). This repo only ships `web_docs.jsonl` (6 fixtures) under `io_data/input_data/`; full corpora are not included.

### 2. Raise synthesis budgets and concurrency

Create a new YAML (copy `quick.yaml`) and point `web_docs` / outputs at the full paths. Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| Corpus size | ~100k docs | `6` |
| `save_num` | `100000` | `100` |
| `minhash_threshold` / `minhash_num_perm` | `0.7` / `128` | already match |
| `section_method` | `uniform` | already `uniform` |
| `temperature` / `top_p` | GPT-4o-mini `0.7` / `1.0` | already match |
| Generator | Llama3-70B (WebR-Basic) / GPT-4o-mini (WebR-Pro) | `qwen/qwen3.5-flash-02-23` |
| `workers` | large thread / API pool | raise above `1` for throughput |

Keep WI:WR ≈ **2:1** via the existing sixths assignment + merge budgets.

### 3. Prefer paper-scale generators and tokenization (optional fidelity)

- Point `model` at a strong OpenAI-compatible endpoint (GPT-4o-mini-class or Llama3-70B-class).
- Upstream MinHash uses Llama3 tokenizer token ids. This repo uses a **whitespace word-shingle** stand-in with the same threshold / `num_perm`.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Llama3 / Qwen SFT training (Sec. 4.2)
- AlpacaEval / Arena-Hard / MT-Bench / IFEval / OpenCompass evaluation
- Full 100k Common Crawl / OpenWebMath / GitHub sampling pipelines
- Parquet export via pyarrow (JSONL stand-in)
- Exact Llama tokenizer MinHash features

Also known stand-ins vs the paper: word-shingle MinHash instead of Llama3 token ids; JSONL instead of Parquet; fixture `domain` labels are illustrative only.
