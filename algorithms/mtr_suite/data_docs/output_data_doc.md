# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `dialogues.jsonl`

One object per synthesized conversation.

| Field | Always | Notes |
|-------|--------|-------|
| `dialogue_id` | yes | e.g. `cluster-0` |
| `cluster_idx` | yes | Source cluster |
| `messages` | yes | Alternating user/assistant turns |
| `turns` | yes | Per-turn query, response, gold doc fields |
| `model` | `--include-extra-fields` | Generator model id |
| `generated_at` | `--include-extra-fields` | UTC ISO timestamp |
| `switch_turn` | `--include-extra-fields` | `-1` if no hard switch |
| `ctxs` | `--include-extra-fields` | Cluster passages |
| `cluster_idx_b` | `--include-extra-fields` | Second cluster index after a topic-switch splice |

## `samples.jsonl`

One object per `(dialogue, turn)` — the conversational retrieval unit.

| Field | Always | Notes |
|-------|--------|-------|
| `sample_id` | yes | `{dialogue_id}::t{turn}` |
| `dialogue_id` | yes | Parent dialogue |
| `turn` | yes | 1-based turn index |
| `messages` | yes | History through this turn |
| `ground_truth_document_idx` | yes | Gold passage index |
| `ground_truth_text` | yes | Gold passage text |
| `ctxs` | yes | Candidate pool for the dialogue |
| `model` / `generated_at` / `switch_turn` | `--include-extra-fields` | Provenance |

## `run.log`

Stage timestamps, cluster membership, per-turn generate/humanize status, write counts. With `--print-llm-io`, full prompts/responses are also logged.

## `eval_mtr.json` / `eval_mtr.jsonl` (from `evaluate.py`)

MTR-EVAL ensemble audit of `samples.jsonl`.

**`summary` fields:** `num_samples`, `query_evidence_alignment` (1–5), `evidence_completeness` (0–1 discriminability rate), `evidence_completeness_scaled` (rate×5, paper-table style), `answer_faithfulness` (1–5), `answer_quality` (1–5), `mean_score`, `failures`, `judge_models`.

**`details` / JSONL row:** `sample_id`, `scores` (ensemble), `per_model`, `reasons` (raw judge text), `skipped_models`.
