# DataMaker-Origin

An open collection of synthetic data generation (SDG) and data curation pipelines from research papers, implemented in one consistent style.

If this collection is useful, please star the repository on GitHub.

## Why this project?

High-quality data curation and SDG are central to building and training LLMs. Many strong methods appear only in papers, often with mismatched open-source code, or none at all. DataMaker-Origin gathers those **data pipelines** into a single, uniform codebase so researchers and engineers can study and run them without reconstructing each paper’s repository.

## What this is

Each package under [`algorithms/`](algorithms/) is one paper’s SDG or data-curation path: loading, synthesis or filtering, prompts, configs, and small fixtures.

Packages are **reference implementations at smoke scale**. They are meant for reading the method, comparing recipes, and prototyping on sample data. Full paper-scale corpora, crawls, training loops, and evaluation harnesses stay out of scope; see each package README for what would be needed to scale up.

## How to use this project

- Learn SDG and data curation methods without digging through fragmented research repositories.
- Compare related pipelines and decide which recipe fits a training-data problem.
- Prototype a method on the included fixtures, then use the package as a reference when you adapt it to your own stack.
- Use the [`explore-pipelines`](.cursor/skills/explore-pipelines/SKILL.md) skill to recommend or compare methods for a use case. Sample prompts:

  - I have company wiki docs and a FineWeb-style replay pool. I want continued pretraining that teaches the model the wiki — which pipeline?
  - I need SFT instruction data from unstructured company PDFs and DOCX.
  - `wrap` vs `synthetic_mixed_training`: both rewrite or synthesize text. When should I pick each?

## How it is built

We reproduce each paper’s SDG and data curation pipeline as closely as practical:

- **Open-source available** — extract and adapt the data-generation and curation code from the upstream repository.
- **No open-source release** — implement from the paper’s method description.

When a package uses a stand-in for a paper component (a cheaper retriever, a smaller model, a fixture-scale corpus), that difference is noted in the package README.

Upstream projects often ship far more than the data pipeline (training loops, experiments, evaluation harnesses). We keep only the SDG and data curation path.

## Get started

1. Pick a training-data job in [`ALGORITHMS_INDEX.md`](ALGORITHMS_INDEX.md).
2. Browse papers in [`ALGORITHMS_PAPERS.md`](ALGORITHMS_PAPERS.md).
3. Read the shared layout in [`STRUCTURE.md`](STRUCTURE.md).
4. Open a package README under [`algorithms/`](algorithms/) and run its `quick.yaml` smoke config.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

Questions or suggestions: TokenLeapAI@gmail.com
