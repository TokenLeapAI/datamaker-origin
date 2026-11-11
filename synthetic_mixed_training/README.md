# Synthetic Mixed Training

**Paper:** Synthetic Mixed Training: Scaling Parametric Knowledge Acquisition Beyond RAG  
**Authors:** Seungju Han, Konwoo Kim, Chanwoo Park, Benjamin Newman, Suhas Kotha, Jaehun Jung, James Zou, Yejin Choi (Stanford University, MIT, University of Washington)  
**arXiv:** [https://arxiv.org/abs/2603.23562](https://arxiv.org/abs/2603.23562)  
**GitHub:** none (this project is built from scratch)

## Pipeline description

This project implements the paper’s **Synthetic Mixed Training** data-generation recipe. Given domain source documents (with optional metadata) and a FineWeb-style replay pool, it synthesizes two complementary training streams—**open-ended QA with explained responses** and **Focal Rewriting Active Reading documents**—formats both with source metadata, mixes them 1:1, injects ~10% replay text, and writes a mixed JSONL corpus for continued pretraining.

Stages:

1. **Load inputs** — source docs (`id`, `text`, optional `doc_name` / `company` / `author`) and replay docs (`id`, `text`).
2. **Synthetic QA pairs** — LLM generates grounded open-ended `Question:` / `Answer:` pairs per source document.
3. **Explained responses** — second LLM pass regenerates each answer with a short explanation (the form used for training).
4. **Active Reading strategies** — LLM proposes document-specific rewrite strategies (`##` headings).
5. **Focal Rewriting AR docs** — rewrite each source under a strategy while conditioning on a synthetic question (“focus on the question”), to diversify document topics.
6. **Metadata formatting** — embed source metadata into QA and focal-AR training text.
7. **Mix + optional packing** — combine QA and focal-AR at 1:1, add FineWeb-style replay at `replay_ratio` (paper `0.1`), optionally pack shuffled instances with an EOD delimiter.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `story_aurora_01`, through stages 1–6 (mixing omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

```json
{
  "id": "story_aurora_01",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison",
  "text": "In the coastal town of Harborwick, the Aurora Clock stood in the square. Every winter solstice, its copper hands glowed blue for exactly seven minutes. Legend said the glow marked when the lighthouse keeper, Tomas Reed, once guided a lost ferry through fog using only the clock's pulse. Tomas kept a logbook under the clock's base, noting ferry names and tide heights. In 1987, the ferry North Star was saved when Tomas timed the glow against a falling tide of 1.4 meters. The town still rings a brass bell when the blue light begins."
}
```

### 2. Synthetic QA pairs → `qa_pairs.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "pair_index": 0,
  "question": "Where is the Aurora Clock located?",
  "draft_answer": "The Aurora Clock is located in the square of the coastal town of Harborwick.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 3. Explained responses → `qa_responses.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "pair_index": 0,
  "question": "Where is the Aurora Clock located?",
  "draft_answer": "The Aurora Clock is located in the square of the coastal town of Harborwick.",
  "response": "Explanation: The first sentence of the article explicitly states that \"the Aurora Clock stood in the square\" within the coastal town of Harborwick.\nAnswer: In the square",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 4. Active Reading strategies → `ar_strategies.jsonl`

```json
{
  "source_id": "story_aurora_01",
  "strategy_index": 0,
  "strategy": "The Story Arc Method\nSince the document is a short narrative with a clear beginning, middle, and end, you can memorize it by visualizing the sequence of events rather than rote memorization.\n*   **The Setting:** Visualize the square in Harborwick and the specific object (Aurora Clock) with its unique copper hands.\n*   **The Event:** Imagine the Winter Solstice night, focusing on the specific sensory detail of the blue glow lasting exactly seven minutes.\n*   **The Legend:** Connect the glow to the lighthouse keeper, Tomas Reed, and the foggy rescue mission.\n*   **The Evidence:** Picture Tomas hiding his logbook under the clock base, noting specific data like ferry names and tide heights.\n*   **The Climax & Resolution:** Recall the year 1987, the specific ferry \"North Star,\" the precise tide height (1.4 meters), and the town's enduring tradition of ringing the brass bell when the light starts.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 5. Focal Rewriting AR docs → `focal_ar_docs.jsonl`

Rewrites the source under the strategy while conditioning on a synthetic question:

```json
{
  "source_id": "story_aurora_01",
  "strategy_index": 0,
  "query_index": 0,
  "strategy": "The Story Arc Method\n...",
  "query": "Where is the Aurora Clock located?",
  "synthetic_document": "Based on the **Story Arc Method** and the narrative provided, here is how we locate the clock by visualizing the story's setting:\n\n1.  **The Setting Visualization**: ...\n2.  **Context Clues**: ...\n3.  **Direct Answer from the Text**: The text states, \"the Aurora Clock stood in the square.\"\n\n**Conclusion:**\nThe Aurora Clock is located in **the square** of the coastal town of **Harborwick**.",
  "doc_name": "The Aurora Clock",
  "company": "QuaLITY Fiction",
  "author": "Mira Ellison"
}
```

### 6. Metadata formatting (training text before mix)

**QA stream:**

```text
Document "The Aurora Clock" of QuaLITY Fiction by Mira Ellison.
Question: Where is the Aurora Clock located?
Explanation: The first sentence of the article explicitly states that "the Aurora Clock stood in the square" within the coastal town of Harborwick.
Answer: In the square
```

**Focal-AR stream:**

```text
Here's a learning strategy.
The Story Arc Method
...
Apply this strategy to the document "The Aurora Clock" of QuaLITY Fiction.
Output: Based on the **Story Arc Method** and the narrative provided, ...
```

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

From `synthetic_mixed_training/`, pick a sample config. Each writes outputs under `io_data/output_data/<sample>/`.

```bash
# Tiny smoke test (1 short fiction doc)
python3 run.py --config io_data/config/quick.yaml

# QuaLITY fiction stories (3 docs)
python3 run.py --config io_data/config/quality3.yaml

# FinanceBench 10-K filings (3 docs)
python3 run.py --config io_data/config/financebench3.yaml

# LongHealth clinical cases (3 docs)
python3 run.py --config io_data/config/longhealth3.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the timestamped run log; off by default

For YAML config keys, input schemas, and output formats, see [data_docs/](data_docs/).
