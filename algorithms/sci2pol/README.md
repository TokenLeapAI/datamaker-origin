# sci2pol

**Paper:** Sci2Pol: Evaluating and Fine-tuning LLMs on Scientific-to-Policy Brief Generation  
**Authors:** Weimin Wu, Alexander C. Furnas, Eddie Yang, Gefei Liu, Akhil Pandey Akella, Xuefeng Song, Dashun Wang, Han Liu (Northwestern University, Brown University)  
**arXiv:** [https://arxiv.org/abs/2509.21493](https://arxiv.org/abs/2509.21493)  
**GitHub:** [https://github.com/WeiminWu2000/Sci2Pol](https://github.com/WeiminWu2000/Sci2Pol) (eval / inference / dataset links only — corpus curation here is from paper Section 3 + Appendix M)

## Pipeline description

This project implements the paper’s **Sci2Pol-Corpus** data-curation recipe. Given Overton-style science–policy citation candidates and three expert paper–brief references, it applies a citation heuristic, two-stage LLM-as-a-judge filtering (coarse then fine), length / executive-summary adjustment for long policies, and in-context polishing into a four-section policy brief, then writes corpus + completion-format JSONL for SFT.

Stages:

1. **Load fixtures** — candidates (`id`, policy + paper fields) and three expert refs (`paper_text`, `brief_text`).
2. **Retrieval heuristic** — keep policies citing ≤ `max_citations` papers; drop missing abstracts.
3. **Coarse LLM filter** — judge abstract vs policy (Appendix M Table 75); keep `Yes`.
4. **Length / summary adjustment** — short policies stay intact; long policies need an executive summary (optionally emit a remaining-text proxy pair).
5. **Fine LLM filter** — judge full paper vs brief + `doc_similarity` (Table 76); keep `Yes` and similarity ≤ `max_doc_similarity`.
6. **In-context polish** — revise draft brief with three expert refs (Table 77) into four sections.
7. **Write outputs** — `sci2pol_corpus.jsonl` + `completion.jsonl`.

It does **not** scrape Overton, build Sci2Pol-Bench, or fine-tune models.

## Example walkthrough (one candidate)

Below is one real path from `quick.yaml` for candidate `cand_aligned_short`, through stages 1–7. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load fixtures

```json
{
  "id": "cand_aligned_short",
  "policy_id": "pol_who_heat_01",
  "policy_text": "Policy Brief: Extreme Heat and Urban Health\nThis brief centers on the study Heat Islands and Mortality by Chen et al. The study finds that nighttime urban heat islands raise elderly mortality by 12% during heat waves. Methods used city-level temperature sensors and vital statistics from 2010-2020. Policy recommendations: expand cool-roof programs, prioritize shade in elderly housing districts, and fund early-warning systems tied to nighttime temperature thresholds.",
  "policy_page_count": 3,
  "cited_paper_count": 1,
  "paper_id": "paper_chen_heat",
  "paper_title": "Heat Islands and Mortality",
  "paper_abstract": "We estimate the effect of urban nighttime heat islands on elderly mortality using sensor networks and vital records across 40 cities (2010-2020). Nighttime heat islands increase heat-wave mortality by about 12%. Cool roofs and targeted shade reduce exposure.",
  "paper_full_text": "Title: Heat Islands and Mortality\nAbstract: ...\nMethods: We link temperature sensors with age-stratified mortality and estimate fixed-effects models.\nResults: A 1C nighttime heat-island premium is associated with a 12% mortality increase during heat waves.\nDiscussion: Cool-roof and shade interventions are promising mitigation levers."
}
```

### 2. Retrieval heuristic

`cited_paper_count=1 ≤ max_citations=3` and abstract present → kept. (Fixture peers with too many citations or empty abstracts are dropped here.)

### 3. Coarse filter → verdict Yes

```json
{
  "verdict": "Yes",
  "scores": {
    "relevance": 5,
    "depth_of_discussion": 4,
    "policy_connection": 5,
    "citation_frequency_emphasis": 5
  }
}
```

### 4. Length adjustment → `cand_aligned_short__short`

`policy_page_count=3 ≤ max_policy_pages=10` → one `short_policy` pair with full policy as `draft_brief` and full paper as `paper_text`.

### 5. Fine filter → pass (`doc_similarity=1`)

```json
{
  "verdict": "Yes",
  "scores": {
    "relevance": 5,
    "depth_of_discussion": 4,
    "policy_connection": 5,
    "citation_frequency_emphasis": 5,
    "doc_similarity": 1
  }
}
```

### 6–7. Polish → corpus + completion

**`sci2pol_corpus.jsonl`:**

```json
{
  "id": "cand_aligned_short__short",
  "paper_id": "paper_chen_heat",
  "paper_text": "Title: Heat Islands and Mortality\n...",
  "draft_brief": "Policy Brief: Extreme Heat and Urban Health\n...",
  "polished_brief": "- Policy Problem: Urban elderly populations face elevated mortality risks during heat waves due to the persistence of nighttime urban heat islands.\n- Scientific Research Findings: Analysis across 40 cities reveals that a 1°C increase in nighttime heat-island intensity is associated with a 12% rise in heat-wave-related mortality among older adults...\n- Scientific Research Study Methods: The authors link high-resolution temperature sensor networks with age-stratified vital records from 2010 to 2020...\n- Policy Implications:\n- Expand cool-roof programs...\n- Prioritize targeted shade installation...\n- Fund early-warning systems calibrated specifically to nighttime temperature thresholds.",
  "pair_kind": "short_policy"
}
```

**`completion.jsonl`:**

```json
{
  "prompt": "Write a standard policy brief based on the following scientific paper. Use sections: Policy Problem; Scientific Research Findings; Scientific Research Study Methods; Policy Implications.\n\nScientific paper:\nTitle: Heat Islands and Mortality\n...",
  "completion": "- Policy Problem: Urban elderly populations face elevated mortality risks...\n- Scientific Research Findings: ...\n- Scientific Research Study Methods: ...\n- Policy Implications:\n- Expand cool-roof programs..."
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

From `sci2pol/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 Overton-style citation fixtures + 3 expert refs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, scores, ...)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in corpus JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing corpus `id`s in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 candidates, 3 short expert refs, flash model). The paper’s Sci2Pol-Corpus pipeline scales from **5.6M** Overton policies → ~**140k** citation pairs → **639** polished pairs with **GPT-o3**. To approximate that **data-generation** pipeline (not Sci2Pol-Bench or SFT), do the following.

### 1. Prepare full Overton-linked candidates

Build a JSONL of citation-linked science–policy pairs with the seed schema (`id`, `policy_id`, `policy_text`, `policy_page_count`, `cited_paper_count`, `paper_id`, `paper_title`, `paper_abstract`, `paper_full_text`, plus `executive_summary` / `remaining_policy_text` for long docs). Paper starts from Overton PDFs + SciSciNet abstracts; this repo only ships tiny fixtures under `io_data/input_data/`.

### 2. Prepare three expert polish references

Replace `expert_refs.jsonl` with three expert-written paper–brief pairs from the paper’s 85 published pairs (style/format only for polishing).

### 3. Raise filtering and polish settings

Create a new YAML (copy `quick.yaml`) and point `candidates` / `expert_refs` / outputs at the full paths. Paper settings vs sample defaults:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| candidates | 5.6M policies → ~140k pairs | 5 fixture rows |
| `max_citations` | ≤3 | already `3` |
| filter / polish model | GPT-o3 | `qwen/qwen3.5-flash-02-23` |
| `max_policy_pages` | 10 | already `10` |
| `max_doc_similarity` | unpublished cutoff | `3` (stand-in) |
| final corpus | 639 pairs | few rows |
| `workers` | batched / API | raise above `1` for throughput |

Point `model` at a strong OpenAI-compatible GPT-o3-class endpoint and raise `workers` for throughput. Keep two-stage filtering + three-ref polish.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Overton.io / GPO / think-tank crawling and PDF/HTML scraping
- SciSciNet abstract lookup
- Sci2Pol-Bench 18-task construction / evaluation
- SFT on LLaMA / Gemma and Sci2Pol-Taxonomy reporting
- Upstream `Eval.py` / `LLM_infer.py`

Also known stand-ins vs the paper: `max_doc_similarity` numeric cutoff is unpublished (fixture uses `3`); long-doc executive summaries are supplied in fixtures rather than extracted manually; default model is a small flash stand-in for GPT-o3.
