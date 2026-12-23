# When to use

Stale instruction-data renovation when you cannot collect a new high-quality SFT corpus and still want to reuse older Alpaca-style rows instead of only filtering them.

Fits when samples have `instruction` / `input` / `output` fields, some rows are noisy or stylistically outdated, and you can spend an LLM pass on evaluation plus targeted rewrites. Typical inputs are earlier public instruction dumps you want to stratify into renovate, reserve, and discard streams before SFT.
