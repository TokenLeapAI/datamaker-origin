# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file unless absolute. Output filenames are basenames placed under `output_dir/run-<timestamp>/`.

| Key | Type | Quick value | Notes |
|-----|------|-------------|-------|
| `seed_data` | path | `../input_data/seed_examples.jsonl` | Labeled seed covariates |
| `corpus` | path | `../input_data/corpus.jsonl` | Retrieval corpus \(\mathcal{R}\) |
| `output_dir` | path | `../output_data` | Parent of run dirs |
| `retrieval_output` | filename | `retrieval.jsonl` | All retrieved ranked docs |
| `retricl_output` | filename | `retricl.jsonl` | RetrICL demo pairs |
| `synth_output` | filename | `synthetic.jsonl` | Final \(\mathcal{D}_{\mathrm{Synth}}\) |
| `run_log` | filename | `run.log` | Per-run log |
| `prompt_icl_example` | str | `icl_example` | RetrICL shot template |
| `prompt_task_inversion` | str | `task_inversion` | Generation template |
| `label_verbalizer` | map | AG News verbalizations | \(\mathcal{V}(y)\) |
| `expansion_factor` | int | `2` | \(K\); paper dozens |
| `retrieval_top_k` | int | `5` | Candidates before filter |
| `sim_min` | float | `0.15` | \(s_\alpha\); paper 0.4 with Contriever |
| `sim_max` | float | `0.95` | \(s_\beta\); paper 0.9 |
| `num_shots` | int | `1` | RetrICL shots in prompt |
| `max_doc_tokens` | int | `120` | \(r_{\max}\); paper 500 |
| `rejection_phrase` | str | `UNABLE TO SUMMARIZE` | Upstream AG News reject |
| `model` | str | `qwen/qwen3.5-flash-02-23` | Teacher LLM |
| `temperature` | float | `0.95` | Upstream default |
| `top_p` | float | `0.9` | Nucleus sampling |
| `max_tokens` | int | `256` | Generation cap |
| `reasoning` | null/bool/str/int/map | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | `1` | Parallel inversions |
| `random_seed` | int\|null | `42` | Shot sampling |
