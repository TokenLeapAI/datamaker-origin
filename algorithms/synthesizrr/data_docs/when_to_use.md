# When to use

Expanding a small labeled classification seed set into diverse synthetic labeled data via retrieval-augmented task inversion.

Fits when you have labeled seed examples plus a domain corpus, and the training target is synthetic labeled classification JSONL. Typical inputs are a handful of labeled headlines or reviews plus RealNews-style articles you want retrieved, paired as RetrICL demonstrations, and inverted into new covariates for the seed label.
