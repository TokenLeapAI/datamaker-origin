# When to use

Long-context pretraining or post-training packing when you have many short documents and want concatenated contexts that follow a similarity-and-dependency order rather than a random shuffle.

Fits when the training target is next-token data, not instruction pairs. Typical inputs are short web or article segments that should be packed into longer windows. No LLM API is required.
