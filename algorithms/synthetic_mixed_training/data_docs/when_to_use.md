# When to use

Domain continued pretraining when you have source documents and want synthetic QA plus focal rewriting mixed with a small replay fraction.

Fits when you have source documents plus a FineWeb-style replay pool, and the training target is a mixed continued-pretraining JSONL corpus. Typical inputs are domain stories, reports, or articles you want turned into explained open-ended QA and Focal Rewriting Active Reading documents, mixed 1:1 with about 10% replay.
