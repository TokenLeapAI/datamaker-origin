# When to use

Pretraining-data selection when you want an LLM (or a DataMan-style rater) to score quality and tag domain, then keep a balanced high-quality slice.

Fits when the corpus is mixed-quality web / code / science text and you can afford one annotation call per document. Typical inputs are unlabeled pretraining documents rather than instruction pairs.
