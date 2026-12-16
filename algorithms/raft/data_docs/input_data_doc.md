# Input data

## `documents`

Controlled by config `doctype`:

| `doctype` | `documents` path | Notes |
|-----------|------------------|-------|
| `general` | `.jsonl`, `.pdf`, or directory of `.pdf` | Domain prose / extracted text |
| `api` | `.json` array | Gorilla API Store objects |

### JSONL (`doctype=general`)

Stand-in for gorilla `raft.py` `txt` / `json` loaders.

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty domain text to chunk |

Quick-run fixture: `io_data/input_data/documents.jsonl` (2 short passages about Berkeley and RAFT).

### PDF (`doctype=general`)

Stand-in for gorilla `raft.py` `doctype=pdf` (PyPDF2 → **pypdf**). Page text is concatenated; chunking uses config `chunker` (`whitespace` or `semantic`).

| Field | Source | Notes |
|-------|--------|-------|
| `id` | filename stem | Must be unique when loading a directory |
| `text` | extracted page text | Must be non-empty after strip |

Place a PDF at the path in `pdf.yaml` (default `io_data/input_data/berkeley_raft.pdf`). This repo does not ship binary PDF fixtures.

### API Zoo (`doctype=api`)

Stand-in for gorilla `raft.py` `doctype=api`. File is a JSON **array** of API Store objects. Each object becomes one chunk (`text = str(object)`); `id = api_name`.

Required fields (upstream TypeError if missing):

| Field | Type | Notes |
|-------|------|-------|
| `user_name` | any | Present |
| `api_name` | non-empty string | Used as document id; must be unique |
| `api_call` | any | Present |
| `api_version` | any | Present |
| `api_arguments` | any | Present |
| `functionality` | any | Present |

Optional upstream fields may also appear (`env_requirements`, `example_code`, `meta_data`, `questions`, …).

Fixture: `io_data/input_data/api_zoo.json` (3 APIs). Config: `io_data/config/api.yaml`.
