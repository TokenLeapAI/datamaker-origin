# biomed_enriched

**Paper:** Biomed-Enriched: Data-Efficient Biomedical Pretraining via Paragraph-Level Annotation  
**Authors:** Rian Touchent, Nathan Godey, Éric de la Clergerie (Inria / Cornell)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2506.20331](https://arxiv.org/abs/2506.20331)  
**Dataset:** [https://huggingface.co/datasets/almanach/Biomed-Enriched](https://huggingface.co/datasets/almanach/Biomed-Enriched)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **Biomed-Enriched** paragraph curation path. Given PMC-style articles, it keeps textual paragraphs of at least `min_tokens`, annotates each kept paragraph for educational score / domain / document type, tags language, builds the BE corpus variants, and writes BE-All as `final.jsonl`.

Stages:

1. **Load articles** — `articles.jsonl`, plus optional PMC-style XML paragraphs from `xml_articles`.
2. **Segment and filter** — strip tags, drop non-textual paragraphs, and keep rows with at least `min_tokens` (paper / smoke `64`).
3. **Stage-1 annotation** — prompt `prompts/annotate.md` for educational score (1–5), domain (`Biomedical` / `Clinical` / `Other`), and document type (`Clinical Case` / `Study` / `Review` / `Other`).
4. **Language identification** — cheap French vs English token heuristic (`fr` or `en`).
5. **Corpus variants** — write BE-Base, BE-Educational (`edu >= edu_threshold`), BE-Clinical, BE-ClinicalCase, BE-French, BE-Prefix, and BE-All. Matching articles are repeated `upsample` times.
6. **Clinical-case extract** — keep paragraphs typed `Clinical Case`; copy BE-All to `final.jsonl`.

It does **not** download PMC OA, train XLM-RoBERTa, or continue pre-train OLMo / ModernBERT.

## Example walkthrough (one clinical-case article)

Real `quick.yaml` smoke run (`run-20261224-180322`). LLM labels can vary across runs.

### 1. Load inputs

The JSON fixture has three articles. Optional XML adds `pmc-xml-1`. After load, the run had 4 articles.

```json
{
  "article_id": "pmc-case-1",
  "paragraphs": [
    {"section_title": "Case", "text": "A 27-year-old woman presented with four episodes of exertional syncope over six months. ..."},
    {"section_title": "Admin", "text": "This draft was circulated to the editorial office for formatting, ..."},
    {"section_title": "Table", "text": "<table><tr><td>12</td><td>34</td></tr></table>"}
  ]
}
```

### 2. Filter → `paragraphs.jsonl`

The table paragraph had 2 tokens and was not textual, so it was dropped. The admin paragraph was kept at this stage (79 tokens). Six paragraphs remained.

### 3–4. Annotate and tag language → `labeled_paragraphs.jsonl`

`pmc-case-1-p0` was labeled `Clinical Case` / `Clinical` / edu `2.0` / `en`. The admin paragraph was `Other` / `Other` / `1.0`. The French case paragraph `pmc-fr-1-p0` was tagged `fr`.

### 5–6. Variants → `final.jsonl`

Educational filtering (`edu >= 3`) kept the review paragraph and the XML hypertension paragraph. Neither matched clinical / clinical-case / French upsampling, so BE-All stayed at two copy-0 articles. Clinical cases (`pmc-case-1-p0`, `pmc-fr-1-p0`) were written separately because their educational scores were below 3.

`run_summary.json`: `"articles": 4`, `"paragraphs": 6`, `"labeled": 6`, `"educational": 2`, `"clinical_cases": 2`, `"be_all": 2`.

One BE-All paragraph text is prefixed with metadata:

```json
{
  "article_id": "pmc-xml-1",
  "copy": 0,
  "paragraphs": [
    {
      "id": "pmc-xml-1-p0",
      "document_type": "Other",
      "domain": "Biomedical",
      "educational_score": 4.0,
      "language": "en",
      "text": "[type=Other|domain=Biomedical|edu=4.0|lang=en] Hypertension guidelines recommend confirming elevated office readings ..."
    }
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

From `biomed_enriched/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 JSON articles + 1 XML article → paragraph filter → annotation → BE variants)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If BE-All or the labeled paragraph set is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 tiny articles, flash chat annotator). The paper segments about 133M PMC paragraphs, labels 400K with Llama-3.1-70B, distills XLM-RoBERTa, and continue-pretrains OLMo / ModernBERT. To approximate that **curation** path (not training), do the following.

### 1. Prepare PMC articles

Replace `articles.jsonl` with article rows (`article_id`, `paragraphs[].section_title`, `paragraphs[].text`). Point `xml_articles` at PMC XML if you want paragraph extraction from `<p>` tags. Full PMC OA dumps are not shipped here.

### 2. Raise annotation coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full corpus. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | PMC OA, ~4.5M articles / 133M paragraphs | 3 JSON articles + 1 XML snippet |
| `min_tokens` | 64 | `64` |
| annotator | Llama-3.1-70B on 400K paragraphs, then XLM-RoBERTa | `qwen/qwen3.5-flash-02-23` on every kept paragraph |
| language ID | langdetect | French/English token heuristic |
| `edu_threshold` | 3 | `3` |
| `upsample` | 10× clinical / clinical-case / French | `10` |

Keep `min_tokens: 64` and `edu_threshold: 3`. Point `model` at a strong annotator. For paper-scale volume, label a seed subset with the LLM and distill a paragraph classifier rather than calling the chat model on every paragraph.

### 3. Prefer a strong annotation endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full PMC Open Access XML download and article reconstruction
- XLM-RoBERTa distillation and 133M-paragraph propagation
- Continual pretraining of OLMo2-7B / ModernBERT and the 8K-context training runs
- Biomedical decoder / encoder benchmarks

Also known stand-ins vs the paper: flash chat annotation of every smoke paragraph; regex `<p>` extraction; a two-language token heuristic instead of langdetect.
