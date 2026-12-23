# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input samples |
| `eval_scores.jsonl` | Per-sample `hpred` and strategy-alignment scores |
| `entropy.jsonl` | Component alignments, \(S_{gap}\), quality \(q\), normalized scores, \(E_{pot}\) |
| `stratify.jsonl` | Original fields plus `stream`, `epot`, `q`, `sgap`, `hpred` |
| `reserved.jsonl` | High-fidelity originals kept unchanged |
| `discarded.jsonl` | Noise, failed evals, skipped renovations, and failed rewrites |
| `marks.jsonl` | Renovation marks for rewritten ids |
| `renovated.jsonl` | Successfully rewritten samples |
| `final.jsonl` | `renovated` rows followed by `reserved` rows |
| `run_summary.json` | Counts, thresholds, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `eval_scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Sample id |
| `ok` | bool | `true` if the eval JSON parsed |
| `hpred` | float | Uncertainty in `[0, 1]` (failed parse → `1.0`) |
| `scores` | object | `ins_1`, `inp_1`, `inp_2`, `out_0`–`out_3` in `[0, 1]` (empty if `ok` is false) |

## `entropy.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Sample id |
| `ok` | bool | Eval parse flag |
| `hpred` | float | Raw uncertainty |
| `s_ins` / `s_inp` / `s_out` | float | Component alignments (`s_inp = max(inp_1, inp_2)`, `s_out = max(out_0..out_3)`) |
| `phi` | object | `{ins, inp, out}` presence flags (`1.0` if the field is non-blank) |
| `sgap` | float | Weighted strategy gap |
| `q` | float | `s_ins + s_inp + s_out` |
| `hpred_n` / `sgap_n` | float | Min-max normalized values |
| `epot` | float | \(\alpha \cdot hpred_n + \beta \cdot sgap_n\) |
| `scores` | object | Raw alignment map |

## `stratify.jsonl`

`id`, `instruction`, `input`, `output`, plus `stream` (`renovate` / `reserve` / `discard`), `epot`, `q`, `sgap`, `hpred`.

## `marks.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Sample id |
| `mark.ins` | int | `0` keep / `1` positive-tone rewrite |
| `mark.inp` | int | `0` keep / `1` story / `2` domain transfer |
| `mark.out` | int | `0` explicit CoT / `1` diverse / `2` dense / `3` semantic |
| `epot` | float | Potential Entropy used for stratification |

## `renovated.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Sample id |
| `instruction` / `input` / `output` | string | Possibly rewritten fields |
| `stream` | string | `renovate` or `reserve` |
| `epot` | float | Potential Entropy |
| `mark` | object | Present on renovated rows |
| `generated_at` | string | UTC timestamp on renovated rows |
| `model` | string | Rewriter model id on renovated rows |

Reserved rows omit `mark`, `generated_at`, and `model`.

## `discarded.jsonl`

`id`, `instruction`, `input`, `output`, `stream`, `epot`. `stream` is `discard`, `skipped_renovate`, or `renovate_failed`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` | int | Input count |
| `evaluated_ok` | int | Successful eval parses |
| `renovate` / `renovated` | int | Stratified renovate count / successful rewrites |
| `reserve` / `discard` | int | Reserved count / discarded count after renovation bookkeeping |
| `final` | int | Rows in `final.jsonl` |
| `tau` / `tau1` / `tau2` | float | Stratification thresholds |
| `alpha` / `beta` | float | Fusion weights used |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
