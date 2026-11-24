# Output data

Each run creates `io_data/output_data/run-<YYYYMMDD-HHMMSS>/`.

| File | Description |
|------|-------------|
| `run.log` | Stage log |
| `passages.jsonl` | Chunked passages `{id, doc_id, index, text}` |
| `initial.jsonl` | Validated synthetic samples `{input, output}` |
| `solved.jsonl` | After rewrite + pass@n: `score == 1.0` (too easy) |
| `learnable.jsonl` | `0 < score < 1` (training sweet spot) |
| `unsolved.jsonl` | `score == 0.0` (too hard) |

Categorized rows always include `score`. With `--include-extra-fields`, also `id`, `model`, `generated_at`.

Empty categories are not written (log notes the skip).
