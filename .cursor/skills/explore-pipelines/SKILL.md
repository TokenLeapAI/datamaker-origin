---
name: explore-pipelines
description: >
  Recommend and compare DataMaker-Origin SDG / data-curation pipelines
  for a use case. Use when choosing or shortlisting methods from the catalog;
  not for how to run a package or I/O schemas.
disable-model-invocation: true
---

# Explore pipelines

## Workflow

1. Read `explore_algorithms/pipelines_catalog.yaml`.
2. Filter by `task_family`, `training_stage`, `modality`, `application_domains`, `when_to_use`.
3. Shortlist up to **3** matching pipelines, ranked by fit.
4. Answer with: recommended id(s) plus a short fit rationale each (why it matches; when comparing, a brief when-not). Stay catalog-level — do not open package README / `data_docs/` unless the catalog row is too thin to explain the fit.

## Do not

- Answer how to run: stages, I/O schemas, config keys, run commands, or caveats from package docs
- Load every algorithm README into context
- Invent tags not already used in the catalog vocabulary
- Treat smoke fixtures as paper-scale corpora
- Recommend more than three pipelines in one answer

## Layout reminder

- Catalog + planning: `explore_algorithms/`
- Packages: `algorithms/<id>/` (independent; run from inside each dir)
- Shared conventions: `STRUCTURE.md`
