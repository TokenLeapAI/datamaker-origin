# boostqa

**Paper:** Large-Scale Diverse Synthesis for Mid-Training  
**Authors:** Xuemiao Zhang, Chengying Tu, Can Ren, Rongxiang Weng, Hongfei Yan, Jingang Wang, Xunliang Cai (Peking University / Meituan)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2508.01326](https://arxiv.org/abs/2508.01326)  
**GitHub:** [https://github.com/ChasyT/BoostQA](https://github.com/ChasyT/BoostQA)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **BoostQA mid-training synthesis** path. Given seed QA / web / book rows, it annotates discipline and difficulty, probes a tiny eval set, upsamples STEM / weak / hard seeds, generates multi-grade and high-difficulty items, refines answers, and decontaminates against a benchmark.

Stages:

1. **Load** — `seeds.jsonl`, `probe.jsonl`, and `benchmark.jsonl` → `loaded_seeds.jsonl` and `benchmark.jsonl`.
2. **Annotate** — prompt `prompts/discipline.md` and `prompts/difficulty.md`. Map difficulty tiers to `H1`–`H5` (`basic`→`H1` … `extreme`→`H5`) → `annotations.jsonl`.
3. **Miniature probe** — prompt `prompts/probe.md` on the probe set and parse an A–D letter. Disciplines with accuracy **≤** the mean are marked weak → `probe_results.jsonl` and `probe_summary.json`.
4. **Seed upsampling** — copy each seed once, plus one extra copy if the discipline is STEM or weak, plus one extra copy if the level is `H4` / `H5` → `upsampled_seeds.jsonl`. Synthesis currently iterates the **original** seeds, not these copies.
5. **Multi-grade and high-difficulty synthesis** — one multi-grade job per original seed, cycling roles `high school` / `college` / `graduate` and types MCQ / essay. Add one high-difficulty MCQ job on the first upsampled STEM or `H4`/`H5` seed. Each job asks for `n_expand` items in the prompt; extra parsed objects are kept → `synth_raw.jsonl` and `synth_parsed.jsonl`.
6. **Answer refinement** — prompt `prompts/refine_mcq.md` or `prompts/refine_essay.md`. Keep items whose refined fields still format as a valid MCQ or essay → `refined.jsonl` and `solvability_decisions.jsonl`. The runner treats format failure as unsolvable; it does not parse a separate solvable flag.
7. **Decontamination** — drop items with a `ngram`-gram overlap against the benchmark or token Jaccard **≥** `sim_threshold`. If nothing remains, keep the first refined item as a fallback with `fallback: true` and still exit 0 → `decontam_decisions.jsonl` and `final.jsonl`.

It does **not** mid-train Llama, download the 350M-seed corpora, or mix KnowEdu.

## Example walkthrough (one incline-speed MCQ)

Real `quick.yaml` smoke run (`run-20261224-170949`). Annotations, probe accuracy, and generated questions can vary across runs.

### 1. Load inputs

```json
{
  "id": "seed-qa-1",
  "source": "qa",
  "seed_format": "QA pair",
  "question": "A 2 kg block slides down a frictionless incline of height 5 m. What is its speed at the bottom if it starts from rest?",
  "answer": "9.9 m/s"
}
```

The fixture has three seeds (QA, web, book), two probe items, and two benchmark rows.

### 2–5. Annotate, probe, synthesize → `synth_parsed.jsonl`

Seeds were labeled Physics/`H2`, Biology/`H1`, and Computer Science and Technology/`H1`. Both probe disciplines scored `1.0`, so both were marked weak. Upsampling wrote two copies of each seed. Synthesis kept four items: three multi-grade jobs plus one high-difficulty MCQ on `seed-qa-1`. The first multi-grade item reused the seed incline question almost verbatim. The high-difficulty row kept the seed level `H2`.

### 6–7. Refine and decontaminate → `final.jsonl`

All four items formatted after refinement and passed decontamination. One kept record:

```json
{
  "id": "syn-1-1",
  "type": "Multiple-Choice",
  "question": "A 2 kg block slides down a frictionless incline of height 5 m. What is its speed at the bottom if it starts from rest?",
  "answer": "B. 9.9 m/s",
  "discipline": "Physics",
  "level": "H2",
  "synth_mode": "multi_grade",
  "role": "high school",
  "seed_id": "seed-qa-1"
}
```

`run_summary.json`: `"seeds": 3`, `"annotated": 3`, `"upsampled": 6`, `"synth_parsed": 4`, `"refined": 4`, `"final": 4`.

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

From `boostqa/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 seeds → annotate / probe → 4 synthesized items → refine → decontam)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1. A decontam fallback can keep one refined row and still exit 0.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock seeds, `n_expand: 1`, flash chat annotator / generator / refiner). The paper synthesizes tens of billions of tokens from ~350M QA pairs, books, and web pages, using DeepSeek-R1 for generation and DeepSeek-V3 for refinement. To approximate that **data-synthesis** path (not mid-training), do the following.

### 1. Prepare seeds, probe, and benchmark

Replace the three input files with seed rows (`id`, `text` or `question`, optional `seed_format`), probe MCQs (`id`, `discipline`, `question`, `gold`), and benchmark texts (`text`). Full seed corpora are not shipped here. Official code is at [ChasyT/BoostQA](https://github.com/ChasyT/BoostQA).

### 2. Raise expansion

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | QA + books + web | 3 mock seeds |
| generator | DeepSeek-R1 | `qwen/qwen3.5-flash-02-23` |
| refiner | DeepSeek-V3 | same flash chat model |
| `n_expand` | 10 | `1` |
| decontam | 10-gram + embedding sim `0.6` | 10-gram + token Jaccard `0.6` |
| probe | checkpointed Llama across 62 disciplines | 2 fixture items |

Raise `n_expand`. Point `model` at a strong generator. To make upsampling affect synthesis volume, wrap the runner; the current jobs still walk original seeds plus one high-difficulty item.

### 3. Prefer paper-scale probes

The smoke probe marks every discipline weak when accuracies tie. Paper probes use trained checkpoints across many disciplines and difficulty levels.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- 20B / 100B token BoostQA synthesis
- Llama-3 mid-training and KnowEdu mixing
- MMLU / CMMLU / GSM8K evaluation
- Fine-tuned Qwen discipline and difficulty classifiers

Also known stand-ins vs the paper: flash chat for every LLM role; token Jaccard instead of embedding decontamination; upsampled copies are written but not consumed by the synthesis loop; solvability is inferred from successful reformatting.
