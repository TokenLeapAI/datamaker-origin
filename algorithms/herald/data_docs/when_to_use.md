# When to use

Use Herald-style annotation when you have formal math statements (Lean-like) and need **natural-language counterparts**, optionally with a checked paraphrase. Training rows live in `kept.jsonl` (`formal` + `informal`, plus `augmented` when NLI passed).

It fits autoformalization / informalization data for theorem proving, especially when later statements depend on earlier definitions. Supply `deps` so translations run in dependency order. This package does not extract Mathlib4 or train the Herald translator.
