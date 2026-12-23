# designer

**Paper:** DESIGNER: Design-Logic-Guided Multidisciplinary Data Synthesis for LLM Reasoning  
**Authors:** Weize Liu, Yongchi Zhao, Yijia Luo, Mingyu Xu, Jiaheng Liu, Yanan Li, Xiguo Hu, Zhiqi Bai, Yuchi Xu, Wenbo Su, Bo Zheng (Alibaba Group / Nanjing University)  
**arXiv:** [https://arxiv.org/abs/2508.12726](https://arxiv.org/abs/2508.12726)  
**GitHub:** none for the synthesis pipeline (project page + HF datasets only)

## Pipeline description

This project implements the paper’s **DESIGNER** data-generation recipe. From seed exam questions it reverse-engineers reusable Design Logics, matches them to raw documents, synthesizes multidisciplinary reasoning questions with long CoT responses, then MinHash-dedups and n-gram-decontaminates.

Stages:

1. **Load inputs** — seed questions, documents, and benchmark strings.
2. **Design Logic extraction** — LLM abstracts reusable steps from each seed (`summary`, `steps`, labels). Failures go to `rejected.jsonl`.
3. **Logic dedup** — Jaccard token overlap stand-in for paper τ=`logic_dedup_threshold` graph dedup; near-duplicates are rejected.
4. **Retrieve candidates** — token Jaccard between each document and each kept logic; keep top `retrieve_k`.
5. **Select + synthesize question** — LLM picks a logic id and writes a grounded question.
6. **Filter question** — n-gram overlap vs benchmarks, then MinHash near-dup vs already kept questions. Filtered questions skip response synthesis.
7. **Response synthesis** — LLM writes `chain_of_thought` and `answer` for surviving questions.
8. **Emit** — `design_logics.jsonl` and `dlr_corpus.jsonl`.

It does **not** fine-tune models, download full exam / book corpora, or run the paper’s embedding retriever.

## Example walkthrough (one seed, one document)

Below is one real path from `quick.yaml` for seed `seed_q1` and document `doc_calvin`. LLM logic, question, and CoT text can vary across runs.

### 1. Load inputs

```json
{
  "id": "seed_q1",
  "discipline": "Natural Science",
  "difficulty": "Hard",
  "question": "A plant leaf appears green because chlorophyll a absorbs mainly blue and red light. If a mutation reduced absorption in the blue band but not the red band, how would the leaf's apparent color under white light most likely change, and why?",
  "answer": "It would appear more yellowish/greenish-yellow because more blue light would be reflected while red absorption continues."
}
```

```json
{
  "id": "doc_calvin",
  "source": "textbook",
  "text": "In photosynthesis, light-dependent reactions in the thylakoid membrane produce ATP and NADPH. The Calvin cycle then uses ATP and NADPH to fix carbon dioxide into sugars inside the stroma. The simplified overall equation is six CO2 plus six H2O yielding one glucose and six O2 under light. Chlorophyll a is the primary pigment absorbing blue and red wavelengths, which is why leaves look green. Mutations that alter pigment absorption bands change which wavelengths are reflected and therefore the perceived leaf color."
}
```

### 2. Design Logic extraction → `design_logics.jsonl`

```json
{
  "logic_id": "logic_seed_q1",
  "seed_question_id": "seed_q1",
  "summary": "This design pattern constructs a 'Hard' difficulty question by presenting a known scientific mechanism, introducing a specific variable mutation that alters one parameter while holding others constant, and requiring the learner to simulate the resulting physical outcome through multi-step causal reasoning. ...",
  "steps": [
    "Establish a baseline scientific fact where an object's observed color is determined by the specific wavelengths it reflects (complementary to absorbed wavelengths).",
    "Introduce a hypothetical modification (e.g., mutation, environmental change) that selectively alters the absorption profile in one specific band while leaving other bands unchanged.",
    "Require the solver to calculate the new reflection spectrum based on the modified absorption and translate this spectral shift into a predicted perceptual change."
  ],
  "discipline": "Natural Science",
  "difficulty": "Hard"
}
```

This run kept all three seed logics (`dedup_rejected=0`).

### 3–7. Retrieve, synthesize, filter, CoT → `dlr_corpus.jsonl`

Jaccard retrieve ranked `logic_seed_q1` and `logic_seed_q3` for `doc_calvin`. The synthesizer selected `logic_seed_q1` and wrote:

```json
{
  "id": "doc_calvin__logic_seed_q1",
  "source_doc_id": "doc_calvin",
  "logic_id": "logic_seed_q1",
  "question": "Chlorophyll a functions as the primary pigment in photosynthetic organisms by absorbing light most efficiently in the blue and red regions of the visible spectrum while reflecting green wavelengths, resulting in the characteristic green appearance of leaves. Consider a hypothetical genetic mutation in an organism that alters its primary pigment such that it loses the ability to absorb any photons in the red wavelength band, while retaining its normal absorption profile for all other wavelengths, including the blue band. Based on the principles of light absorption and reflection, determine the new dominant perceived color of the leaves of this mutant organism.",
  "chain_of_thought": "First, we analyze the normal function of Chlorophyll a as described in the document. The text states that Chlorophyll a is the primary pigment that absorbs blue and red wavelengths. ... Therefore, the dominant perceived color changes from Green to Yellow.",
  "answer": "Yellow"
}
```

`--include-extra-fields` also writes `model`, `generated_at`, `rationale`, `source`. This smoke run kept 3 corpus rows (`doc_newton`, `doc_calvin`, `doc_git`) and wrote no `rejected.jsonl` rows.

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

From `designer/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 seed questions, 3 docs, 2 benchmark strings)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, …)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `dlr_corpus.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Exit code 1 if no logics remain, no corpus rows are kept, or any generation failure occurred.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 seed questions, 3 documents, flash chat model, Jaccard retrieve / dedup). The paper scales DESIGNER to large exam banks and book / web corpora with embedding retrieval. To approximate that **data-generation** path (not SFT or evals), do the following.

### 1. Prepare full seeds and documents

Replace `questions.jsonl` with multidisciplinary exam items (`id`, `question`, optional `discipline`, `difficulty`, `answer`). Replace `documents.jsonl` with textbook / web passages (`id`, `text`, optional `source`). Replace `benchmarks.jsonl` with real eval strings (`text` or `question`).

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full inputs. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds / docs | large question banks + book/web corpora | 3 questions, 3 docs |
| logic dedup | τ=0.85 embedding graph | `logic_dedup_threshold: 0.85` Jaccard |
| retrieval | Qwen3-Embedding-style | token Jaccard, `retrieve_k: 2` |
| logics | ~120K | 3 seeds |
| decontam | 13-gram vs real benchmarks | `decontam_ngram: 13` vs 2 fixture strings |
| MinHash | paper near-dup filter | `minhash_threshold: 0.9` |
| generator | strong reasoning LLM | `qwen/qwen3.5-flash-02-23` |
| `workers` | multi-process at scale | `1` (accepted; run is serial) |

Raise token limits and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Model SFT / evals on DESIGNER corpora
- Full question-bank and book / web downloads
- Embedding retrieval and graph-based logic dedup

Also known stand-ins vs the paper: Jaccard retrieve / logic dedup; flash chat model; tiny decontam fixture.
