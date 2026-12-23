# When to use

High-quality medical VQA (5-option MCQ) from document figures when you want generator–verifier LMMs to keep only strong items.

Fits when you have Biomedica-style figure records with caption, context, labels, and optional images, and the training target is medical visual SFT JSONL plus a completion-format export. Typical inputs are clinical imaging or light-microscopy figures you want rubric-guided, multi-stage verified, letter-rebalanced, and lightly decontaminated.
