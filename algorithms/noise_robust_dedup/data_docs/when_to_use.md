# When to use

De-duplicating noisy OCR / abridged news-like text where n-gram LSH fails.

Fits when near-duplicates share meaning but not surface n-grams, and you can afford an LLM (or, at paper scale, a trained cross-encoder) on bi-encoder candidate pairs. Typical inputs are historical or web news articles with OCR errors, reprints, and light rewrites.
