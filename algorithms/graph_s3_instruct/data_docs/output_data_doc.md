# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `sft_steps.jsonl` (minimum)

Raw retained trajectories decomposed into step instances (\(\mathcal{D}_{\textrm{SFT}}\)).

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `{seed}::raw::{kind}::step{n}` |
| `seed_id` | string | |
| `step` | int | 1-based |
| `question` | string | |
| `state_text` | string | Serialized state **before** the action |
| `thought` | string | NL reasoning trace |
| `action` | string | Explore Entity / Choose Relation / Finish |
| `objects` | list[str] | Entities, triples, or answers |
| `source` | string | Always `raw` |

## `rl_steps.jsonl` (minimum)

Refined trajectories with stepwise rewards (\(\mathcal{D}_{\textrm{RL}}\)).

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `{seed}::refined::{kind}::step{n}` |
| `seed_id` | string | |
| `step` | int | |
| `question` | string | |
| `state_text` | string | |
| `thought` | string | |
| `action` | string | |
| `objects` | list[str] | |
| `reward` | float | Eq. 8 \(\ell_t\) (1.0 on golden refined steps) |
| `golden_subgraph` | list[str] | Formatted triples |
| `source` | string | Always `refined` |

## `trajectories.jsonl`

One summary row per rollout attempt (`kept`, `drop_reason`, lengths, action lists).

## Extra fields (`--include-extra-fields`)

`model`, `generated_at`, `rollout_kind`, `raw_length`, `refined_length`.
