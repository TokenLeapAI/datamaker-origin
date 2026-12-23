# When to use

Use EntiGraph-style synthesis when you have a **small domain corpus** and need more diverse continued-pretraining text than the raw documents provide. The useful output is `kept.jsonl` (`text` plus the entity list), not instruction pairs.

It fits closed-book domain adaptation: textbooks, niche articles, or proprietary notes whose facts appear rarely. Pair this with a separate CPT / replay mix; the package itself only writes synthetic relation paragraphs.
