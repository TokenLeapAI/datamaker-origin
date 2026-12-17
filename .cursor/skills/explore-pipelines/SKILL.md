---
name: explore-pipelines
description: >
  Query and explore DataMaker-Origin SDG / data-curation pipelines.
  Use when recommending a method for a use case, comparing algorithms,
  finding how to run a package, or checking input/output schemas.
disable-model-invocation: true
---

# Explore pipelines

## Workflow

1. Read `explore_algorithms/pipelines_catalog.yaml`.
2. Filter by `task_family`, `training_stage`, `modality`, `application_domains`, `when_to_use`.
3. For shortlisted ids, open only that package:
   - `algorithms/<id>/README.md`
   - `algorithms/<id>/data_docs/` (config / input / output / when_to_use)
4. Answer with: fit rationale, stages, I/O, run command, caveats.

## Do not

- Load every algorithm README into context
- Invent tags not already used in the catalog vocabulary
- Treat smoke fixtures as paper-scale corpora
- Put full stage walkthroughs or YAML key docs into answers when the package README / `data_docs/` already cover them — point there instead

## Layout reminder

- Catalog + planning: `explore_algorithms/`
- Packages: `algorithms/<id>/` (independent; run from inside each dir)
- Shared conventions: `STRUCTURE.md`
