# linkqa

**Paper:** LinkQA: Synthesizing Diverse QA from Multiple Seeds Strongly Linked by Knowledge Points  
**Authors:** Xuemiao Zhang, Can Ren, Chengying Tu, Rongxiang Weng, Hongfei Yan, Jingang Wang, Xunliang Cai (Peking University / Meituan)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/rc314159-creator/linkQA](https://github.com/rc314159-creator/linkQA)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **LinkSyn** path. Given seed QA, it annotates knowledge points, discipline, and difficulty; consolidates KPs; builds a co-occurrence graph; hybrid-samples KP paths; picks attribute-matched seeds; diffuses novel QA; refines answers; and decontaminates against a tiny eval fixture.

Stages:

1. **Load** — `seeds.jsonl`; snapshot to `loaded_seeds.jsonl`.
2. **Annotate** — prompt `prompts/knowledge.md`, `prompts/discipline.md`, and `prompts/difficulty.md`. Keep up to 3 KPs. Empty KP lists fall back to `general knowledge`. Difficulty labels map to `H1`–`H5` (`H0` for other).
3. **KP consolidation** — prefix + edit-distance clusters, then co-occurrence-vector clusters at `kp_cosine`. Multi-KP clusters are renamed with `prompts/merge_kp.md`. Each seed keeps at most 3 mapped KPs.
4. **KP graph** — undirected co-occurrence edges; `phi` maps each KP to seed ids → `kp_graph.json`.
5. **Hybrid path sampling** — `mix_lambda` coverage walks and the rest popularity walks. `num_paths: 1` forces a single coverage path. Sample a target discipline and difficulty from the YAML distributions, start a walk of length `walk_length`, and fall back to length 1 if needed.
6. **Attribute-guided instance sampling** — for each KP on a path, pick an unused seed whose primary discipline matches the target and whose `H_label` is closest to the target. Write `seed_groups.jsonl`.
7. **Diffusion synthesis** — prompt `prompts/synth_essay.md` or `prompts/synth_mcq.md` from the chosen seeds (`gen_num` new items). Drop invalid / repetitive / unparsable items. Retry once with a JSON-only instruction if the first parse is empty.
8. **Answer refinement** — prompt `prompts/refine_essay.md` or `prompts/refine_mcq.md`. Parse failures keep the original answer fields.
9. **Quality + decontamination** — drop invalid or repetitive blobs, 10-gram overlap with `eval_bench.jsonl`, or token cosine ≥ `decontam_cosine` vs a bench item → `final.jsonl`.

It does **not** train Llama mid-training runs, download the 50B-token LinkQA corpus, or mix LinkQA with KnowEdu.

## Example walkthrough (one coverage path, one kept essay)

Real `quick.yaml` smoke run (`run-20261222-211127`). Annotations, walks, and generations can vary across runs.

### 1. Load inputs

```json
{
  "id": "s4",
  "type": "Essay-Question",
  "question": "Write f(x) = x^2 - 6x + 5 in vertex form and give the vertex.",
  "answer": "f(x) = (x-3)^2 - 4, vertex (3, -4)."
}
```

The fixture has five algebra / line seeds (`s1`–`s5`) and two unrelated eval items used only for decontamination.

### 2. Annotate → `annotated_seeds.jsonl`

```json
{
  "id": "s4",
  "kp": ["Quadratic functions", "Vertex form of a quadratic equation", "Completing the square"],
  "primary_discipline": "Mathematics",
  "secondary_discipline": "Algebra",
  "H_label": "H2"
}
```

All five seeds were labeled Mathematics. `s5` was Analytic Geometry; the others were Algebra.

### 3–4. Consolidate + graph → `kp_graph.json`

Edit-distance merge mapped `Quadratic equations` / `Quadratic formula` / `Quadratic functions` to **Quadratic Equations and Functions**. Co-occurrence merge mapped the three line-form KPs to **Linear Equations and Intercepts** and `Nature of roots` to **Discriminant of a quadratic equation**. The graph had 7 nodes and 8 edges. `Linear Equations and Intercepts` was isolated (only `s5`).

### 5–6. Paths + seeds → `sampled_paths.jsonl` / `seed_groups.jsonl`

`num_paths: 2` and `mix_lambda: 0.5` sampled one coverage path and one popularity path:

- `coverage-1`: `Vertex form of a quadratic equation` → `Quadratic Equations and Functions`, seeds `s4`, `s1`, target `H2`
- `popularity-1`: `Properties of square roots` → `Quadratic Equations and Functions`, seeds `s3`, `s1`, target `H4`

### 7–9. Synthesize, refine, filter → `final.jsonl`

This run parsed 4 essay items and kept all 4 after refinement and decontam. One coverage item:

```json
{
  "id": "coverage-1-1",
  "type": "Essay-Question",
  "question": "Consider the quadratic function f(x) = ax^2 + bx + c ... derive the general expression for the discriminant Δ in terms of a and k. ...",
  "final_answer": "Discriminant: Δ = -4ak. Condition for one real solution: k = 0.",
  "level": "H2",
  "path": ["Vertex form of a quadratic equation", "Quadratic Equations and Functions"],
  "seed_ids": ["s4", "s1"],
  "policy": "coverage"
}
```

`run_summary.json`: `"seeds": 5`, `"paths": 2`, `"groups": 2`, `"synth_raw": 4`, `"final": 4`.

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

From `linkqa/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 algebra seeds → KP graph → 2 paths → essay synthesis → refine → decontam)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock algebra seeds, `walk_length: 2`, `num_paths: 2`, essay format, flash chat annotator / synthesizer / refiner). The paper extracts KPs from a large open QA pool, builds a graph over ~10M atomic KPs, samples long walks, synthesizes with DeepSeek-R1, refines with DeepSeek-V3, and decontaminates against 9 benchmarks before mid-training. To approximate that **LinkSyn data** path (not continued pretraining or MMLU evals), do the following.

### 1. Prepare a seed QA pool and eval holdouts

Replace `seeds.jsonl` with QA rows (`id`, `question`, `answer`, optional `type`). Replace `eval_bench.jsonl` with the development / evaluation items you want decontaminated against. WebQA / MathQA / RedStone dumps and the nine paper benchmarks are not shipped here.

### 2. Raise walk and synthesis knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | WebQA, MathQA, RedStone, … | 5 mock algebra items |
| KP extractor | fine-tuned Qwen2.5-14B-Instruct | flash chat + JSON parse, max 3 KPs |
| `walk_length` | optimal `3` | `2` |
| `mix_lambda` | `0.5` | `0.5` |
| `num_paths` | large walk budget | `2` |
| synthesizer | DeepSeek-R1 | `qwen/qwen3.5-flash-02-23` |
| refiner | DeepSeek-V3 | same flash chat model |
| decontam | 10-gram + embedding cosine vs 9 benches | 10-gram + token cosine vs 2 fixture items |

Raise `num_paths` and `gen_num`. Point `model` at a strong teacher. Set `question_format` to `multiple_choice` if you want MCQ synthesis.

### 3. Prefer paper-scale KP extraction

Official code is at [rc314159-creator/linkQA](https://github.com/rc314159-creator/linkQA). This stand-in uses one chat model for KP, discipline, difficulty, merge, synthesis, and refine.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full open-source QA aggregation and 10M-KP consolidation
- Fine-tuned Qwen KP / discipline / difficulty labelers
- DeepSeek-R1 generation and DeepSeek-V3 refinement at 50B-token scale
- Human expert KP and solvability audits
- Llama-3 1.7B / 8B / 16B mid-training and MMLU / CMMLU / C-Eval evals

Also known stand-ins vs the paper: chat annotation instead of fine-tuned extractors; token cosine instead of embedding decontam; tiny fixture graph; essay-only smoke YAML.
