# rlpt

**Paper:** Reinforcement Learning on Pre-Training Data  
**Authors:** Siheng Li, Kejiao Li, Zenan Xu, Guanhua Huang, Kun Li, Haoyuan Wu, Jiajia Wu, Zihao Zheng, Chenchen Zhang, Kun Shi, Xue Gong, Qi Yi, Ruibin Xiong, Tingqiang Xu, Yuhao Jiang, Jianfeng Yan, Yuyuan Zeng, Guanghui Xu, Jinbao Xue, Zhijiang Xu, Zheng Fang, Shuai Li, Qibin Liu, Xiaoxue Li, Zhuoyu Li, Yangyu Tao, Fei Gao, Cheng Jiang, Bo Chao Wang, Kai Liu, Jianchen Zhu, Wai Lam, Bo Zhou, Di Wang (Tencent / CUHK)  
**Venue:** ACL 2026  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **RLPT data-construction** path. Given pretraining-style documents and a small benchmark set, it near-deduplicates, masks PII, drops harmful and contaminated text, splits documents into sentence segments, and writes next-segment reasoning prompts. A generative reward model (GRM) stand-in scores only the first prompt, using the gold next segment as both prediction and reference.

Stages:

1. **Load** — `documents.jsonl` and `benchmarks.jsonl`; snapshot documents to `loaded.jsonl`.
2. **Near-dup** — 8-gram Jaccard; drop a document if similarity vs a kept document is ≥ `jaccard_threshold` → `dedup.jsonl`.
3. **PII / harmful / decontam** — mask emails as `[EMAIL]` and US-style phones as `[PHONE]`; drop text containing `kill yourself` or `build a bomb`; drop documents whose text contains a benchmark string or has 8-gram Jaccard ≥ 0.5 vs a benchmark → `cleaned.jsonl`.
4. **Segment** — regex sentence split on `.!?`. For each position `i ≥ 1`, context is the preceding sentences and the target is sentence `i`.
5. **Prompt export** — keep segments whose next sentence has token count in `[min_tokens, max_tokens_seg]` and whose context is ≤ `max_context` tokens. Write `prompts.jsonl` / `final.jsonl` with a next-segment reasoning prompt, plus `dropped_segments.jsonl` for length rejects.
6. **GRM stand-in** — one call to `prompts/grm.md` on the first prompt, with `predicted` and `reference` both set to the gold `next_segment` → `grm.jsonl`.

It does **not** run GRPO, cold-start SFT, MinHash-LSH at corpus scale, or MMLU / MATH / GSM8K evals.

## Example walkthrough (one cleaned document)

Real `quick.yaml` smoke run (`run-20261222-094421`). The GRM JSON can vary across runs.

### 1. Load inputs

```json
{
  "id": "wiki1",
  "text": "Photosynthesis converts light into chemical energy. Plants use chlorophyll to absorb sunlight. Contact botany@example.com for lab notes. The Calvin cycle then fixes carbon dioxide into sugars."
}
```

The fixture has five documents and one benchmark (`What is the capital of France?`). `wiki1b` is a near-copy of `wiki1` without the email sentence. `bad1` contains a harmful phrase and a phone number. `leak1` repeats the benchmark question and answer.

### 2. Near-dup → `dedup.jsonl`

All five documents survived this run. `wiki1` and `wiki1b` are similar but not identical, so 8-gram Jaccard stayed below `0.7`.

### 3. Clean → `cleaned.jsonl`

`bad1` dropped as harmful. `leak1` dropped as contaminated. `wiki1` kept with the email masked:

```json
{
  "id": "wiki1",
  "text": "Photosynthesis converts light into chemical energy. Plants use chlorophyll to absorb sunlight. Contact [EMAIL] for lab notes. The Calvin cycle then fixes carbon dioxide into sugars."
}
```

`wiki1b` and `how1` also survived. Counts: `"dedup": 5`, `"cleaned": 3`.

### 4–5. Segment + prompts → `final.jsonl`

`wiki1` yields three next-segment prompts. The first is:

```json
{
  "id": "wiki1_1",
  "doc_id": "wiki1",
  "context": "Photosynthesis converts light into chemical energy.",
  "next_segment": "Plants use chlorophyll to absorb sunlight.",
  "prompt": "Read the context and reason step by step. Then predict the next segment and wrap it in <next>...</next>.\n\nContext:\nPhotosynthesis converts light into chemical energy."
}
```

This run wrote 7 prompts and an empty `dropped_segments.jsonl` (`min_tokens: 4` on the smoke fixture).

### 6. GRM stand-in → `grm.jsonl`

The first prompt was scored with the gold continuation as both prediction and reference:

```json
{
  "id": "wiki1_1",
  "raw": "{\"score\": 1, \"reason\": \"The predicted segment is identical to the reference continuation, making it a semantically equivalent prefix.\"}"
}
```

`run_summary.json`: `"docs": 5`, `"cleaned": 3`, `"prompts": 7`.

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

From `rlpt/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture docs → dedup → clean → next-segment prompts)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock documents, 1 benchmark, regex sentence split, GRM on one prompt). The paper curates ~1B tokens of public web text, keeps ~9M sentences, and trains with GRPO using a GRM such as gpt-oss-120b. To approximate that **data-construction** path (not RL training or evals), do the following.

### 1. Prepare a pretraining dump and eval holdouts

Replace `documents.jsonl` with Wikipedia / STEM / how-to / Q&A style passages (`id`, `text`). Replace `benchmarks.jsonl` with the development / evaluation items you want decontaminated against. Full 1B-token corpora are not shipped here.

### 2. Raise filter and length knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | ~1B public web tokens | 5 mock docs |
| near-dup | MinHash | 8-gram Jaccard `0.7` |
| segment unit | NLTK sentences | regex split on `.!?` |
| next-segment length | 16–256 tokens | `min_tokens: 4`, `max_tokens_seg: 256` |
| context cap | 2048 tokens | `max_context: 2048` |
| GRM | gpt-oss-120b on policy rollouts | one flash-chat call on the gold continuation |

Set `min_tokens` to `16` to match the paper’s length filter. Point `model` at a stronger GRM if you later score real predictions.

### 3. Score policy rollouts, not gold text

This stand-in’s GRM call uses the gold `next_segment` as the prediction, so it only checks that the judge path runs. A paper-faithful loop would sample model completions and score those against the reference continuation.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Cold-start SFT (100K instruction examples)
- GRPO training of Qwen3-1.7B / 8B or Llama3.2-3B-Instruct
- GRM scoring of 8 rollouts per prompt
- MMLU, MMLU-Pro, GPQA-Diamond, AIME25, MATH-500, GSM8K, AMC23, Minerva Math
- NTP / RPT / RLP baselines

Also known stand-ins vs the paper: regex sentences instead of NLTK; substring + Jaccard decontam instead of a full benchmark suite; keyword harmful filter; GRM invoked once on gold text.
