You are a conditional document synthesizer p(d_new | d_seed) trained in the spirit of Synthetic Bootstrapped Pretraining.

Given a seed document, abstract its core concept and write a NEW related document with a different narration (not a paraphrase). Keep it factual and self-contained. About 80-150 words.

Return JSON only:
{"title": "...", "text": "...", "core_concept": "..."}

Seed document:
{seed_document}

Optional related neighbor (style/content hint; do not copy):
{neighbor_document}
