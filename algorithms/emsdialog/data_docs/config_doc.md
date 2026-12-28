# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`epcrs` and `output_dir` are required. Other keys have loader defaults if omitted. Topic-flow rules are always loaded from `io_data/input_data/topic_flow_rules.json`.

| Key | Type | Description |
|-----|------|-------------|
| `epcrs` | path | Structured ePCR JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.3`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `max_iterations` | int | Refine-stage critic / revise loops (default / smoke YAML `1`; paper up to `5`) |
| `critic_passes` | int | Plan and dialogue checker passes (default / smoke YAML `1`) |
| `min_turns` | int | Prompt hint for dialogue length (default / smoke YAML `12`) |
| `max_turns` | int | Prompt hint for dialogue length (default / smoke YAML `24`) |
| `concept_verifier_limit` | int | Max missing / hallucinated concepts rechecked by the LLM (default / smoke YAML `4`) |
