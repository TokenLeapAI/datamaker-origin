# When to use

Low-resource pretraining-data curation when you have a noisy target-language web dump and want to inject English knowledge, then filter real documents without human quality labels.

Fits when you can translate a small high-knowledge English seed set, treat those translations as temporary positives, and keep a top-scoring slice of the real corpus. Typical inputs are Cosmopedia-style English passages plus MADLAD / CommonCrawl documents in the target language.
