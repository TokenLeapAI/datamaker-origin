# When to use

Pretraining-corpus reduction when you have a large redundant sentence pool and want a smaller high-entropy subset instead of a random slice of the same size.

Fits when lexical diversity is the selection target, a shared BASE prefix should be kept, and a same-size random control is useful for comparison. Typical inputs are Wikipedia- or OPUS-style sentences for encoder pretraining.
