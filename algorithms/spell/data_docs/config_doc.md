# Config keys (`quick.yaml`)

`load_config` requires the path, output, prompt, and log keys below. Decoding and loop knobs have loader defaults if omitted; `quick.yaml` sets every key listed here. Paths are relative to the config file directory unless absolute. Output basenames are placed under a fresh `output_dir/run-<timestamp>/` at run time.

| Key | Type | Description |
|-----|------|-------------|
| `clusters` | path | Cluster JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `questions_output` | filename | Questioner JSONL name |
| `grounding_output` | filename | Grounding-filter JSONL name |
| `responses_output` | filename | Responder JSONL name |
| `verifications_output` | filename | Verifier JSONL name |
| `kept_output` | filename | Kept solvable-pair JSONL name |
| `filtered_output` | filename | Filtered-pair JSONL name |
| `run_log` | filename | Log file name |
| `prompt_questioner` | stem | Questioner prompt under `prompts/` (`questioner`) |
| `prompt_questioner_history` | stem | History questioner prompt (`questioner_with_history`) |
| `prompt_responder` | stem | Responder prompt (`responder`) |
| `prompt_grounding` | stem | No-document grounding prompt (`grounding`) |
| `prompt_verifier` | stem | Verifier prompt (`verifier`) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.); loader default `qwen/qwen3.5-flash-02-23` |
| `temperature` | float | Questioner and responder chat temperature; loader default `0.7` (`quick.yaml`: `0.3`) |
| `max_tokens` | int | Questioner and responder max generation tokens; loader default `1024` (`quick.yaml`: `800`) |
| `reasoning` | string | Loaded from YAML (quick: `none`); this package’s chat helper does not currently forward it |
| `n_question_docs` | int | Documents shown to the questioner; remaining cluster docs act as responder distractors; loader default `2` |
| `group_size` | int | Responder samples per question (`G`); loader default `2` |
| `verifier_votes` | int | Equivalence votes per response; loader default `2` |
| `history_size` | int | Max kept QAs retained as questioner memory; loader default `2` |
| `max_clusters` | int | Cap on clusters read from the fixture / corpus; loader default `2` |

Grounding and verifier calls ignore YAML `temperature` / `max_tokens` and use `temperature=0.0`, `max_tokens=256`.
