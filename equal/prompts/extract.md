You extract instruction-tuning question-answer pairs from a document.

Ignore ads, markup, and boilerplate. Extract at most 2 high-quality pairs.
Return JSON only:
{"pairs": [{"question": "...", "answer": "..."}]}
If none exist, return {"pairs": []}.

Document:
{document}
