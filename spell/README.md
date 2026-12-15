# SPELL (`spell`)

Minimal quick-run of the **data synthesis** loop from
[SPELL: Self-Play Reinforcement Learning for Evolving Long-Context Language Models](https://arxiv.org/abs/2509.23863)
(Yang et al.), based on [yangzy39/SPELL](https://github.com/yangzy39/SPELL) prompts.

Roles (shared OpenRouter model):

1. Questioner over a subset of docs (+ history memory)
2. Grounding filter (answer without docs; discard if matches reference)
3. Responder over the full doc set (incl. distractors), group size \(G\)
4. Verifier majority vote vs reference
5. Emit kept solvable pairs (+ Gaussian questioner reward proxy)

It does **not** run GRPO / VeRL training or Ultra-Fineweb/DocMath at scale.


## Supported tasks

- Label-free long-context QA synthesis via questioner / responder / verifier self-play roles

## Prerequisites

- Python 3.10+
- OpenRouter API key via `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)`

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

| Key | Paper / upstream | Quick |
|-----|------------------|-------|
| docs | Ultra-Fineweb / DocMath clusters | tiny `clusters.jsonl` |
| \(G\) | 8 | `group_size: 2` |
| verifier votes | \(G\) | `verifier_votes: 2` |
| \(m\) question docs | 5 | `n_question_docs: 2` |
| history \(L\) | 3 | `history_size: 2` |
| policy | single trained LLM | shared OpenRouter model |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `clusters.jsonl` with `{id, task, documents:[{id,text},…]}`.

**Output:** `run-<timestamp>/` with `questions.jsonl`, `grounding.jsonl`, `responses.jsonl`, `verifications.jsonl`, `kept.jsonl`, `filtered.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Per-cluster LLM/parse failures are logged; other clusters continue.
- Exit code 1 if no pairs are kept.
