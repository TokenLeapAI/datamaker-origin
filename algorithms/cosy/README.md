# cosy

**Paper:** CoSy: Conversational Synthesis for Grounded Question Answering  
**Authors:** Patrick Huber, Arash Einolghozati, Rylan Conway, Kanika Narang, Matt Smith, Waqar Nayyar, Adithya Sagar, Ahmed Aly, Akshat Shrivastava (Meta Reality Labs)  
**Venue:** GEM 2026  
**Paper page:** [https://aclanthology.org/2026.gem-main.2/](https://aclanthology.org/2026.gem-main.2/)  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **CoSy** conversational synthesis path. Given grounded passages, it drops short contexts, builds a Markov conversation graph over links L1/L2/L3, samples chains, generates each turn with style and coreference constraints, and keeps conversations whose answers are short and context-grounded.

Stages:

1. **Load and filter documents** — keep rows whose `context` has at least `min_context_chars`.
2. **Build conversational graph** — start node `EMPTY` plus links `L1` (entity), `L2` (style), `L3` (coreference). Unpublished paper weights are replaced with uniform valid transitions.
3. **Sample conversational chains** — for `num_conversations`, assign a kept document and sample `conversation_length` links.
4. **Execute links into turns** — for each link, sample `layman` or `expert` style and prompt the matching template; parse JSON `{cot, question, answer}`.
5. **Curate conversations** — drop empty QA, answers longer than `max_answer_words`, or answers with no content-token overlap with the context.

It does **not** download CoQA / QuAC / web corpora, run Llama-3 70B locally, or train student models.

## Example walkthrough (one Maris conversation)

Real `quick.yaml` smoke run (`run-20261224-190726`). Sampled chains and generated turns can vary with `seed` and the LLM.

### 1. Load and filter

The fixture has 4 passages. `d4` (`Too short.`) was dropped at `min_context_chars: 80`. Three documents remained.

```json
{
  "doc_id": "d1",
  "source": "web",
  "context": "The coastal town of Maris fitted a new tidal gauge on the old stone pier in 2019. Harbor master Lena Ortiz uses the gauge to warn fishing boats when the evening tide rises above 2.4 meters. After a winter storm damaged the pier stairs, volunteers rebuilt the landing with recycled timber from the closed cannery."
}
```

### 2–3. Graph and chain → `chains.jsonl`

Conversation `c1` used document `d1` and sampled chain `["L3", "L1", "L2"]`. `c2` used `d2` and `["L3", "L2", "L1"]`.

### 4–5. Turns and curation → `final.jsonl`

Both conversations passed curation. `c1` turns:

```json
[
  {"link": "L3", "style": "layman", "question": "What is the specific water level threshold that triggers her warning system?", "answer": "The warning system is triggered when the evening tide rises above 2.4 meters."},
  {"link": "L1", "style": "layman", "question": "Who is the harbor master that actually uses this gauge to warn the boats?", "answer": "The harbor master who uses the tidal gauge to warn fishing boats is Lena Ortiz."},
  {"link": "L2", "style": "layman", "question": "Where did the volunteers get the recycled timber used to rebuild the pier landing?", "answer": "The volunteers used recycled timber from the closed cannery."}
]
```

`run_summary.json`: `"loaded_docs": 4`, `"filtered_docs": 3`, `"chains": 2`, `"raw_conversations": 2`, `"final": 2`.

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

From `cosy/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 fixture docs → 3 kept → 2 conversations of length 3)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If no document survives filtering, or curation keeps no conversation, the run raises and exits non-zero.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock passages, 2 conversations of length 3, flash chat model). The paper synthesizes CoQA / QuAC in-domain conversations and up to 1M CoSy Web conversations, then trains ~1B student models. To approximate that **synthesis** path (not student training), do the following.

### 1. Prepare grounded documents

Replace `docs.jsonl` with rows (`doc_id`, `source`, `context`). CoQA / QuAC passages or web documents are the paper sources. Full dumps are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `docs` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | CoQA / QuAC passages or web docs | 4 mock passages |
| conversation length | e.g. 3, variable at scale | `conversation_length: 3` |
| scale | 10k / 100k / 1M conversations | `num_conversations: 2` |
| generator | paper synthesis LM (student eval uses Llama-style models) | `qwen/qwen3.5-flash-02-23` |
| graph weights | unpublished transition probabilities | uniform over valid edges |
| links | L1 entity, L2 style, L3 coreference | same three links |

Raise `num_conversations` and `conversation_length`. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong generation endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- CoQA / QuAC / web corpus download
- Student-model training and CoQA / QuAC / summarization / GLUE-style evaluation

Also known stand-ins vs the paper: flash chat model; uniform graph transitions; a cheap token-overlap grounding check and answer-length cap instead of the paper’s full curation stack.
