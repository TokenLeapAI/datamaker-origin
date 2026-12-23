# When to use

Pretraining-corpus auditing when you want exact-duplicate counts, frequent n-grams, regex PII hits, and a cheap benchmark-contamination upper bound before training.

Fits when you have a document JSONL plus optional eval items, and you need a report rather than a filtered training set. Typical inputs are web or curated pretraining dumps you want to inspect for copies, boilerplate n-grams, contact strings, and leaked benchmark prompts.
