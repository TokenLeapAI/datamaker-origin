# When to use

Closed-loop domain QA synthesis when you want difficulty rewrite and solved / learnable / unsolved categorization for fine-tuning.

Fits when you have domain documents plus optional few-shot demos, and the training target is SFT QA JSONL bucketed by base-model solvability. Typical inputs are domain passages you want chunked, BM25-retrieved, majority-vote validated, and rewritten harder or easier.
