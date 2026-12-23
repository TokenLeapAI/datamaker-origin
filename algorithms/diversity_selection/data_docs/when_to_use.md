# When to use

Pretraining subset selection when you want both reference-set usefulness and coverage across clusters, rather than a global top-k by one score.

Fits when you have a candidate pool plus a small reference set, and a cheap cluster-and-visit loop is enough to prototype diversity-aware keeping. Typical inputs are mixed-quality pretraining documents and a handful of task or LM reference texts.
