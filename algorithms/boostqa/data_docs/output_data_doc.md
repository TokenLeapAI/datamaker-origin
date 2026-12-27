# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` | Stage 1 snapshot of seeds |
| `benchmark.jsonl` | Stage 1 snapshot of benchmark rows |
| `annotations.jsonl` | Discipline, difficulty tier, and `H*` level |
| `probe_results.jsonl` | Probe predictions |
| `probe_summary.json` | Per-discipline accuracy, mean, and weak set |
| `upsampled_seeds.jsonl` | Seed copies after STEM / weak / hard upsampling |
| `synth_raw.jsonl` | Raw synthesis responses |
| `synth_parsed.jsonl` | Formatted generated items |
| `refined.jsonl` | Items that still formatted after refinement |
| `solvability_decisions.jsonl` | Format-based solvable flags |
| `decontam_decisions.jsonl` | N-gram overlap, max Jaccard, keep flag |
| `final.jsonl` | Mid-training QA records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1. If every refined item is dropped by decontamination, the fallback keeps the first refined row, writes `fallback: true`, and exits 0.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `syn-{job}-{n}` |
| `type` | string | `Multiple-Choice` or `Essay-Question` |
| `question` | string | Generated question |
| `answer` | string | MCQ answer or essay `final_answer` |
| `text` | string | Training-style concatenation of question and answer |
| `discipline` / `level` | string | Copied from the source seed annotation |
| `synth_mode` | string | `multi_grade` or `high_difficulty` |
| `role` | string | `high school`, `college`, or `graduate` |
| `seed_id` | string | Source seed |
| `fallback` | bool | Present only on the decontam fallback row |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` / `annotated` / `upsampled` / `synth_parsed` / `refined` / `final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
