# When to use

Synthesize or refine electronic medical record corpora when you need staged Critic–Adviser–Reviser loops rather than a single-pass generator.

Fits when you can name a discharge diagnosis, supply demographic target distributions, and list section completeness criteria, and the training target is synthetic EMR text rather than real chart dumps. Typical inputs are ICD-style condition ids plus a small reference table of sex and age-bin masses.
