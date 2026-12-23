# When to use

When you have a task definition (and passages) and want high-potential synthetic RL samples without hand-labeled training sets.

Fits when you have a task definition, optional demos, and a passage corpus, and the training target is RL-ready grounded `(input, output)` samples selected by pass rate. Typical inputs are GSM8K-style task specs plus a passage JSONL you want retrieved, majority-vote labeled, and difficulty-adapted from base-model solvability.
