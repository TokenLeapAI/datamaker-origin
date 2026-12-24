# When to use

Post-training instruction curation when downstream SFT mixtures reuse overlapping public datasets and you want to sample from upstream leaf sources instead of concatenating every derived dump.

Fits when you have dataset documentation plus instruction rows keyed by dataset id, and the goal is a provenance-aware subset rather than new synthetic QA. Typical inputs are HuggingFace-style dataset cards and the instruction JSONL those cards describe.
