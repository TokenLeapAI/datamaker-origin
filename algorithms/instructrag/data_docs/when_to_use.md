# When to use

Use InstructRAG rationale synthesis when you already have **QA pairs plus a passage corpus** and want explicit denoising supervision: a rationale that cites retrieved docs and derives the gold answer. Keepers in `kept.jsonl` can later serve as ICL demos or SFT targets (training itself is out of scope here).

It fits knowledge-intensive RAG where retrieved text is noisy and you want verifiable answers. The substring check is the paper’s cheap consistency filter, so gold answers should appear as surface strings when the rationale is faithful.
