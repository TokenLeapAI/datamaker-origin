# When to use

PPL pruning with a tiny reference split when you want a cheap perplexity band over a pretraining pool.

Fits when the corpus is unlabeled text and the decision is keep or drop by a low, medium, or high perplexity band. Typical inputs are mixed-quality documents where a small held-out reference can score the rest before pretraining.
