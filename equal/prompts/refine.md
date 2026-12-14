You refine extracted QA pairs for instruction tuning.

Drop pairs with missing answers, mismatched responses, or improper formatting.
Rewrite remaining pairs to be clear and self-contained.
Return JSON only:
{"pairs": [{"question": "...", "answer": "..."}]}

Candidate pairs JSON:
{pairs_json}
