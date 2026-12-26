# When to use

Knowledge-grounded JSON synthesis when you have a KG with overlapping attributes and want diverse but fact-checked records rather than unconstrained generation.

Fits when exclusive attributes such as acute vs chronic must stay consistent, and generated facts should be grounded in a 2-hop neighborhood of the sampled subspace. Typical inputs are a small domain KG plus a JSON schema for the target records.
