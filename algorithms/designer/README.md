# DESIGNER

**Paper:** DESIGNER: Design-Logic-Guided Multidisciplinary Data Synthesis for LLM Reasoning  
**Authors:** Weize Liu, Yongchi Zhao, Yijia Luo, Mingyu Xu, Jiaheng Liu, et al. (Alibaba Group / Nanjing University)  
**arXiv:** [https://arxiv.org/abs/2508.12726](https://arxiv.org/abs/2508.12726)  
**GitHub:** none for the synthesis pipeline (project page + HF datasets only)

## Pipeline description

This project implements the paper’s **DESIGNER** data-generation recipe. From seed exam questions it reverse-engineers reusable Design Logics, matches them to raw documents via retrieve-and-generate, synthesizes multidisciplinary reasoning questions with long CoT responses, then MinHash-dedups and 13-gram-decontaminates.

Stages:

1. **Load seeds** — questions + documents + tiny benchmark strings.
2. **Design Logic extraction** — LLM abstracts reusable steps from seed questions.
3. **Logic dedup** — Jaccard stand-in for paper τ=0.85 graph dedup.
4. **Retrieve candidates** — token-overlap stand-in for embedding retrieval.
5. **Select + synthesize question** — LLM picks a logic and writes a grounded question.
6. **Response synthesis** — long CoT + short answer.
7. **Filter** — MinHash near-dup + 13-gram decontamination.
8. **Emit** — `dlr_corpus.jsonl` + `design_logics.jsonl`.

## Example walkthrough

Seed question about chlorophyll absorption → Design Logic about “baseline mechanism + partial perturbation + predict outcome” → matched to a photosynthesis document → synthesized leaf-color mutation question → CoT answer “Black”.

## Prerequisites

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Full paper-scale pipeline

To approach the paper’s scale you still need: large question banks and book/web corpora, Qwen3-Embedding-style retrieval, ~120K logics, full MinHash/13-gram decontam against real benchmarks, stronger generators, and separate SFT/eval outside this repo.
