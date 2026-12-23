# When to use

Select high-quality and/or diverse subsets when pretraining should use fewer tokens without giving up coverage.

Fits when you have a mixed-quality pretraining pool and can afford one LLM quality call per document, then a cheap embedding-density pass for diversity. Typical inputs are unlabeled web or wiki-style documents rather than instruction pairs. Ask-LLM keep and Density keep are produced as two separate slices of the same pool.
