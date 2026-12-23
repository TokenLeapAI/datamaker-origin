# When to use

When building math pretraining text from web pages that already have extracted `domain` and `text`.

Fits when you need a cheap math-content / quality / near-dup filter before continued pretraining, and the catalog of pages is small enough for heuristic scores rather than a trained MathScore or KenLM model. Typical inputs are StackExchange-style proofs, arXiv-like lemmas, and noisy web scraps you want to keep or drop before mixing into a math corpus.
