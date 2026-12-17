# Pipeline explore skill — plan & data to collect

Editable planning doc for building a Cursor/Grok Build **project skill** that helps query and explore the SDG / data-curation pipelines under `algorithms/`.

## Goal

A thin skill that **routes** the agent across ~68 independent packages:

1. **Recommend** — given a use case (noisy web, math, RAG docs, …), shortlist fitting pipelines
2. **Compare** — side-by-side differences between related methods
3. **Navigate** — stages, I/O schema, how to run `quick.yaml`
4. **Adapt** — what input shape is needed to plug a custom corpus into a pipeline

**Design rule:** skill = navigation + selection rules; each package’s `README.md` / `data_docs/` remain the source of truth. Do **not** dump every README into `SKILL.md`.

---

## Why a skill (vs grepping alone)

| Already have | Missing for “query & explore” |
| --- | --- |
| Shared layout (`STRUCTURE.md`) | Cross-pipeline **catalog** the agent reads first |
| Per-package README (stages, run, walkthrough) | Consistent **when / when-not** guidance |
| Complete `data_docs/` schemas (config / input / output) | Shared **taxonomy / tags** for filtering |
| Root README algorithm table (citation index) | Machine-readable fields for recommend / compare |

Rough audit (as of this doc): ~68 packages; only ~half have `when_to_use.md`, and many of those are one vague line (or stubs). Schema docs (`config_doc` / `input_data_doc` / `output_data_doc`) are largely complete.

---

## What the skill should teach the agent

1. Read the **catalog** first → shortlist by tags / when_to_use
2. Open only the relevant `algorithms/<id>/README.md` and `data_docs/`
3. Answer recommend / compare / run / adapt questions from that subset
4. Respect package independence (install & run from inside each algorithm dir)

Skill location: **project** skill under `.cursor/skills/explore-pipelines/` (thin router; catalog lives in `explore_algorithms/`).

Related explore assets live under `explore_algorithms/` (this plan + `pipelines_catalog.yaml`).

---

## What to collect / prepare first

### Priority 1 — Machine-readable catalog (highest leverage)

Create one file (done for 3 pilots):

- `explore_algorithms/pipelines_catalog.yaml`

One record per algorithm. Suggested schema (edit fields as needed):

```yaml
# Example record — not production data
- id: synthetic_mixed_training
  path: algorithms/synthetic_mixed_training/
  paper_title: "Synthetic Mixed Training: Scaling Parametric Knowledge Acquisition Beyond RAG"
  arxiv: "https://arxiv.org/abs/2603.23562"
  authors_short: "Han et al."
  task_family: synth_qa   # see taxonomy below
  training_stage: cpt     # pretrain | cpt | sft | rl | warmup
  modality: text
  input_type: domain_docs_plus_replay
  output_type: mixed_cpt_jsonl
  needs_llm: true
  needs_model_scores: false   # PPL / embeddings / classifier if true
  cost_tier: llm_heavy        # cheap_rules | small_model | llm_heavy
  scale_notes: "Smoke via quick.yaml; paper-scale needs full source + FineWeb-style replay."
  when_to_use: >
    Domain continued pretraining when you have source documents and want
    synthetic QA + focal rewriting mixed with a small replay fraction.
  related: [active_reading, wrap, entigraph]
  stages:
    - load
    - synthesize_qa
    - explain_answers
    - ar_strategies
    - focal_rewrite
    - metadata_format
    - mix_and_optional_pack
  io_summary:
    required_inputs: ["source docs: id, text (+ optional metadata)", "replay docs: id, text"]
    final_output: "mixed JSONL CPT corpus"
    byo_corpus: true
  prerequisites:
    - OPENAI_API_KEY (OpenAI-compatible client)
  fidelity: paper_reimplementation   # open_source_extract | paper_reimplementation
  docs:
    readme: algorithms/synthetic_mixed_training/README.md
    config: algorithms/synthetic_mixed_training/data_docs/config_doc.md
    input: algorithms/synthetic_mixed_training/data_docs/input_data_doc.md
    output: algorithms/synthetic_mixed_training/data_docs/output_data_doc.md
    when_to_use: algorithms/synthetic_mixed_training/data_docs/when_to_use.md
  run: |
    cd algorithms/synthetic_mixed_training/
    pip install -r requirements.txt
    python3 run.py --config io_data/config/quick.yaml
```

### Priority 2 — Normalize `when_to_use.md`

Status to fix:

- [ ] Add `when_to_use.md` for packages that lack it (~half the catalog)
- [ ] Rewrite one-line / stub files to a shared template
- [ ] Fix broken stubs (e.g. empty or placeholder content)

**Template** (copy into each `algorithms/<id>/data_docs/when_to_use.md`):

```markdown
# When to use

**Good for:** …

**Needs:** … (input shape, LLM, reference model, embeddings, …)

**Alternatives:** … (related pipeline ids)
```

Keep catalog `when_to_use` in sync with these files (or generate catalog fields from them later).

### Priority 3 — Controlled taxonomy / tags

Agree a **small vocabulary**; do not invent new tags per package.

**`task_family` (operation-ish):**

- `filter`
- `dedup`
- `select`
- `score`
- `rewrite`
- `synth_qa`
- `synth_instruct`
- `rag_synth`
- `domain_adapt`
- `safety_filter`
- `multimodal`
- `agent_traj`
- `corpus_eval`   # e.g. “what’s in my data” style
- `other`         # use sparingly; prefer extending the list deliberately

**`training_stage`:**

- `pretrain`
- `cpt`
- `sft`
- `rl`
- `warmup`

**`modality`:**

- `text`
- `image-text`
- `doc-code`
- `math`
- `science`
- `medical`
- `agent`
- `multimodal-other`

**`cost_tier`:**

- `cheap_rules`
- `small_model`
- `llm_heavy`

**Domain / signal tags** (optional multi-select lists on each record):

- Domain: `general_web`, `math`, `code`, `science`, `medical`, `legal`, `agents`, `rag`
- Signal: `heuristic`, `ppl`, `embedding`, `llm_judge`, `classifier`, `diversity`, `influence`

Edit this vocabulary here before bulk-tagging:

```text
(add / remove / rename tags below as you settle the schema)

task_family:
training_stage:
modality:
cost_tier:
domain_tags:
signal_tags:
```

### Priority 4 — Stage graph (compact)

Most package READMEs already list stages. For the catalog, keep a short ordered list only, e.g.:

`load → synthesize_qa → explain → mix → write_jsonl`

Enough for “what does this pipeline do?” without opening the full README every time.

### Priority 5 — I/O contract summary (one screen)

Full schemas stay in `data_docs/`. Catalog only needs:

- Required input fields (human-readable)
- Final output artifact + key fields
- Bring-your-own corpus vs paper-scale download required

### Priority 6 — Prerequisites & fidelity

- API keys / GPU / special models
- `open_source_extract` vs `paper_reimplementation`
- Known gaps vs the paper (1–2 lines if important)

Helps “can I run this tomorrow?” queries.

---

## What *not* to put in the skill

- Full stage walkthroughs → package `README.md`
- Full YAML key docs → `data_docs/config_doc.md`
- Prompt text dumps → `prompts/`
- Generated artifacts → `io_data/output_data/` (gitignored)

---

## Suggested prep plan

1. [x] Finalize catalog schema + tag vocabulary (this doc; refine as pilots grow)
2. [x] Create `explore_algorithms/pipelines_catalog.yaml` with 3 pilots
3. [x] Write thin project skill at `.cursor/skills/explore-pipelines/SKILL.md`
4. [ ] Backfill one row per algorithm from root README + package READMEs (semi-automated OK)
5. [ ] Rewrite / add all `when_to_use.md` files to the shared template
6. [ ] Optional later: `scripts/list_pipelines.py --tag math` if hand-filtering the catalog gets noisy

---

## Draft skill outline (for later `SKILL.md`)

Edit freely; implement only after the catalog exists.

```markdown
---
name: explore-pipelines
description: >
  Query and explore DataMaker-Origin SDG / data-curation pipelines.
  Use when recommending a method for a use case, comparing algorithms,
  finding how to run a package, or checking input/output schemas.
---

# Explore pipelines

## Workflow

1. Read `explore_algorithms/pipelines_catalog.yaml`.
2. Filter by task_family, training_stage, modality, application_domains, when_to_use.
3. For shortlisted ids, open that package README + data_docs only.
4. Answer with: fit rationale, stages, I/O, run command, caveats.

## Do not

- Load every algorithm README into context
- Invent tags not in the catalog vocabulary
- Treat smoke fixtures as paper-scale corpora
```

---

## Open decisions (fill in while editing)

| Decision | Options / notes | Choice |
| --- | --- | --- |
| Catalog format | YAML vs JSON | YAML |
| Catalog path | `explore_algorithms/pipelines_catalog.yaml` | chosen |
| Skill name | `explore-pipelines` | chosen |
| Skill storage | project `.cursor/skills/explore-pipelines/` | chosen |
| Explore assets dir | `explore_algorithms/` (catalog + this plan) | chosen |
| Auto-invoke skill? | default off (`disable-model-invocation: true`) vs ambient | off for now |
| Keep `when_to_use.md` as source of truth? | yes → generate catalog fields / no → catalog only | |
| Who tags packages? | manual / LLM-assisted draft then human review | |

---

## Notes / scratch

(Use this section while editing.)

-
-
-
