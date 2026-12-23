# When to use

Large-scale pretraining corpus filtering when you want a FineWeb-style quality/quantity trade-off rather than aggressive single-score pruning.

Fits when the pool is already extracted web documents and you can score category, readability, tokenization density, and a quality proxy before Rule 5. Typical inputs are Common Crawl / FineWeb-style pages. The default smoke path is LLM-free and uses heuristic stand-ins for the paper’s fastText annotators.
