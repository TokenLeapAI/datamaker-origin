# When to use

Synthesizing soft gain labels and selector knowledge-distillation data when you want RAG passage-selection preference alignment.

Fits when you have QA items with pre-retrieved passages, and the training target is selector KD JSONL with soft scores for positives and negatives. Typical inputs are question–answer items with Contriever-style context lists you want scored by contrastive gain and filtered so the best-gain passage has exact-match success.
