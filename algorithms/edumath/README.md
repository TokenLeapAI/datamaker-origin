# edumath

**Paper:** EDUMATH: Generating Standards-aligned Educational Math Word Problems  
**Authors:** Bryan R. Christ, Penelope Molitz, Beau LeBlond, Zachary Gottesman, Jonathan Kropko, Thomas Hartvigsen (University of Virginia)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/bryanchrist/EDUMATH](https://github.com/bryanchrist/EDUMATH)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **EDUMATH** path. Given seed MWPs, ASDIV items, and grade/standard targets, it writes readable solutions, checks standards, generates new MWPs, deduplicates, judges Meets-All-Criteria, retries failures once, and optionally customizes one target to a student interest. The paper ASDIV pool has no SOL labels; this fixture already includes `grade` and `standard`.

Stages:

1. **Load** — `seeds.jsonl`, `asdiv.jsonl`, and `targets.jsonl`; snapshot all three.
2. **ASDIV solutions** — if an ASDIV item has no solution, prompt `prompts/generate_solution.md` with seed examples → `asdiv_solutions.jsonl`.
3. **Solution quality + rewrite** — prompt `prompts/judge_solution.md`. On `No`, prompt `prompts/rewrite_solution.md` once. A parsed rewrite is kept without a second quality judge → `asdiv_curated.jsonl`.
4. **Standards check** — prompt `prompts/check_standard.md`. Keep `Yes` items → labeled ASDIV rows.
5. **Few-shot MWP generation** — for each target, sample `fewshot_k` examples (same standard, else same grade) and prompt `prompts/generate.md`. Retry up to `max_gen_attempts` on format failure or duplicate → `format_kept.jsonl`.
6. **Dedup** — drop generated questions that match a seed or an earlier generation after normalization.
7. **MaC judging** — prompt `prompts/judge.md`. On failure, regenerate once with the judge reason, then re-judge.
8. **Interest customization** — if `interest` is set, generate one extra MWP for the first target with `about {interest}`, then MaC-judge / retry the same way.
9. **Export** — labeled ASDIV rows plus MaC synthetic rows → `final.jsonl`. ASDIV rows are written with `mac: true` after the standards check; they are not sent through the MaC judge.

It does **not** collect teacher annotations, train ModernBERT / Gemma, or run KTO.

## Example walkthrough (one grade-4 ASDIV item and one generated MWP)

Real `quick.yaml` smoke run (`run-20261223-212714`). Generations and MaC decisions can vary across runs.

### 1. Load inputs

```json
{
  "id": "asdiv_g4_add",
  "grade": 4,
  "standard": "4.CE.1",
  "math_topic": "1. Single-step or multistep addition and/or subtraction with whole numbers less than 1,000,000",
  "question": "A school library checked out 248 books on Monday and 176 books on Tuesday. How many books did the library check out in those two days?",
  "solution": ""
}
```

The fixture has 3 solved seeds, 2 ASDIV items, and 3 generation targets.

### 2–4. ASDIV curation

`asdiv_g4_add` received a generated column-addition solution ending in `The final answer is 424.` `asdiv_g5_frac` already had a solution. Both passed the solution-quality judge and the standards check.

### 5–8. Generate, judge, customize

All three targets produced parseable MWPs. `tgt_g3_add` and `tgt_g5_frac` passed MaC. `tgt_g4_divrem` failed MaC twice and was dropped; the judge labeled both the original and retry remainder solutions as not high quality. The dinosaurs interest item failed once, then passed on retry.

### 9. Export → `final.jsonl`

Five rows: two labeled ASDIV items, two MaC synthetic items, and one interest item.

```json
{
  "id": "tgt_g3_add",
  "source": "synthetic",
  "grade": 3,
  "standard": "3.CE.1",
  "question": "During the school science fair, the 3rd grade class collected a total of 450 paperclips on Monday and 280 paperclips on Tuesday. They used 615 paperclips to make a giant art sculpture. How many paperclips are left over?",
  "mac": true
}
```

`run_summary.json`: `"n_seeds": 3`, `"n_asdiv": 2`, `"n_asdiv_labeled": 2`, `"n_generated": 3`, `"n_mac": 3`, `"n_final": 5`, `"interest": "dinosaurs"`.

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

From `edumath/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (ASDIV solutions → standards → 3 targets → MaC judge → dinosaurs interest)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every synthetic item is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 seeds, 2 ASDIV items, 3 targets, flash chat generator / judge). The paper labels 1,027 ASDIV grade 3–5 items for Virginia SOLs, generates ~3,000 MWPs with Llama 3.3 70B IT, has teachers annotate four criteria, and keeps items marked Meets All Criteria by both humans and Gemma 3 27B. To approximate that **data-generation** path (not SFT / KTO or classifier training), do the following.

### 1. Prepare seeds, ASDIV items, and standard targets

Replace `seeds.jsonl` and `asdiv.jsonl` with MWP rows (`id`, `grade`, `standard`, `math_topic`, `question`, optional `solution`). Replace `targets.jsonl` with grade / standard / topic rows. Full ASDIV and the STEM teacher annotations are not shipped here. Official code is at [bryanchrist/EDUMATH](https://github.com/bryanchrist/EDUMATH).

### 2. Raise generation coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| ASDIV | 1,027 grade 3–5 items | 2 mock items |
| generator | Llama 3.3 70B IT | `qwen/qwen3.5-flash-02-23` |
| MaC judge | teachers + Gemma 3 27B | flash chat yes/no |
| generation scale | ~3,000 MWPs | 3 targets + 1 interest item |
| `fewshot_k` | paper few-shot pool | `2` |

Raise the target list. Point `model` at a strong math-capable endpoint. Set `interest` to a student topic, or leave it empty to skip stage 8.

### 3. Prefer teacher MaC labels

The smoke judge is an LLM yes/no stand-in for the paper’s four criteria: solvability, accuracy, educational appropriateness, and standards alignment.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Human / Llama ASDIV SOL labeling at 1,027-item scale
- Prolific teacher annotation and disagreement adjudication
- ModernBERT MaC classifier training
- Gemma 3 12B SFT + KTO and EDUMATH 12B / 30B filtering

Also known stand-ins vs the paper: flash chat for every LLM role; two fixture ASDIV items; LLM MaC instead of teacher labels.
