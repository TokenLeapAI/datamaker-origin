# Project structure

DataMaker-Origin is a **catalog of independent algorithm packages**. Each subdirectory under `algorithms/` is one paper’s synthetic data generation (SDG) or data curation pipeline, implemented in a shared layout so you can move between methods without relearning the repo each time.

Pipeline-specific behavior (stages, prompts, schemas) lives in that package’s own `README.md` and `data_docs/`. This file only describes the **shared conventions**.

## Repository layout

```text
datamaker-origin/
├── README.md                 # Project intro
├── ALGORITHMS_INDEX.md       # Use-case index of committed packages
├── ALGORITHMS_PAPERS.md      # Paper citations for packages
├── STRUCTURE.md              # This file — shared layout conventions
├── LICENSE                   # Apache-2.0
├── .gitignore                # Ignores **/output_data/** and local notes
├── common_lib/               # Optional thin shared helpers (not a framework)
│   └── llm.py                # OpenAI-compatible client, chat retries, --print-llm-io
└── algorithms/               # One directory per paper / method
    └── <algorithm>/
        ├── README.md
        ├── run.py
        ├── requirements.txt
        ├── lib/
        ├── prompts/              # Present when the pipeline uses LLM prompts
        ├── data_docs/
        └── io_data/
            ├── config/
            ├── input_data/
            └── output_data/      # Generated; gitignored
```

Algorithms remain **independent packages** — install and run each method from inside its own directory. The root `common_lib/` helpers are **optional**; packages may keep inline LLM boilerplate or import from `common_lib.llm` by adding the repo root to `sys.path`.

## Per-algorithm package

Every algorithm directory follows the same skeleton:

| Path | Role |
| --- | --- |
| `README.md` | Paper citation, pipeline stages, how to run, sample walkthrough, full-scale notes |
| `run.py` | CLI entry point (`python3 run.py --config …`) |
| `requirements.txt` | Python deps for that package only |
| `lib/` | Config loading, I/O helpers, parsing, and stage logic |
| `prompts/` | Prompt templates as `*.md` (name referenced from YAML) |
| `data_docs/` | Schemas and key docs for config / inputs / outputs |
| `io_data/config/` | YAML run configs (e.g. `quick.yaml`) |
| `io_data/input_data/` | Small fixture JSON / JSONL for smoke runs |
| `io_data/output_data/` | Run outputs (timestamped or named); not committed |

Some packages add extra entry points (e.g. eval scripts) when the paper’s data path needs them. The core SDG / curation path still goes through `run.py`.

### `lib/`

Typical modules (names vary by method):

- `config.py` — load YAML, resolve paths relative to the config file, bind an output run directory
- `io_utils.py` — JSONL read/write, prompt template load/fill
- `parse.py` — extract structured fields from LLM text
- Additional modules for method-specific stages (chunking, retrieval, mixing, filtering, …)

### `prompts/`

- One Markdown file per LLM call template
- Config keys usually store the **template name** (without `.md`); code loads `prompts/<name>.md`
- Placeholders are filled at runtime (document text, prior stage fields, etc.)

### `data_docs/`

Documentation only — no runtime code. Common files:

| Doc | Contents |
| --- | --- |
| `config_doc.md` | YAML keys, types, defaults vs paper settings |
| `input_data_doc.md` | Input JSON/JSONL field schemas |
| `output_data_doc.md` | Intermediate and final output schemas (when present) |
| `when_to_use.md` | When this method fits a use case (when present) |
| `README.md` | Index of the docs above (when present) |

### `io_data/`

**Config** (`io_data/config/*.yaml`):

- Paths are relative to the config file unless absolute
- Sample configs are intentionally small (`quick.yaml`, `*3.yaml`, …) for smoke tests
- Prefer plain names (`quick.yaml`), not a `config_` filename prefix

**Input** (`io_data/input_data/`):

- Fixture JSON / JSONL only (enough to exercise the pipeline)
- Full paper-scale corpora are not shipped; see each package README for how to scale up

**Output** (`io_data/output_data/`):

- Created at runtime (often `run-<timestamp>/` or a named sample folder)
- Listed in `.gitignore` (`**/output_data/**`); do not commit generated artifacts

## How to run any algorithm

```bash
cd algorithms/<algorithm>/
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Optional: override default OpenRouter-compatible base URL
# export OPENAI_BASE_URL=https://api.openai.com/v1

python3 run.py --config io_data/config/quick.yaml
# Many packages also support: --print-llm-io
```

LLM calls use an **OpenAI-compatible client** (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`). Default base URL is typically OpenRouter; point it at OpenAI, vLLM, or another compatible endpoint as needed.

Optional shared helpers live in [`common_lib/llm.py`](common_lib/llm.py) (`make_client`, `chat`, `log_llm_io`). New or slim packages can import them; existing packages are not required to migrate. From a package under `algorithms/<name>/`, put the **repo root** on `sys.path` (two levels up from `run.py`).

## Scope boundaries

Each package aims to include **only** the SDG / data curation pipeline from the paper:

- **In scope:** data loading, synthesis / filtering / selection stages, prompts, configs, small fixtures, output schemas
- **Out of scope:** model training loops, large-scale eval harnesses, full upstream dumps, unrelated experiments

When upstream open-source code exists, we extract the data path from it. Otherwise we implement from the paper’s method description. Details and fidelity notes live in that algorithm’s `README.md`.

## Adding a new algorithm

1. Create `algorithms/<algorithm>/` with the skeleton above (`run.py`, `lib/`, `io_data/`, `data_docs/`, `requirements.txt`, `README.md`; add `prompts/` if needed).
2. Ship a tiny `io_data/config/quick.yaml` and matching fixture under `io_data/input_data/`.
3. Document config / I/O schemas under `data_docs/`.
4. Mirror an existing package’s README structure (paper metadata → pipeline → example → prerequisites → run → full-scale notes).
5. For LLM stages, prefer [`common_lib/llm.py`](common_lib/llm.py) (see `noise_robust_dedup` / `error_norm_truncation`) unless the pipeline needs custom reasoning or parse-retry logic.
6. Add a row to the papers table in [`ALGORITHMS_PAPERS.md`](ALGORITHMS_PAPERS.md), and add the package to [`ALGORITHMS_INDEX.md`](ALGORITHMS_INDEX.md).
