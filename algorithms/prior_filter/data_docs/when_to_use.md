# When to use

Fast statistical pretraining-data filter when perplexity filtering is too expensive. It is a good fit for noisy web, code, or math corpora when you do not want to host a reference language model.

Fits when each row is already a document or token block and the next step is continued pretraining on a retained median-like slice. Typical inputs are mixed-quality dumps where outliers show up as unusual function-word vs content-word mix. The smoke path uses whitespace tokens and whole fixture documents rather than GPT-2 512-token blocks.
