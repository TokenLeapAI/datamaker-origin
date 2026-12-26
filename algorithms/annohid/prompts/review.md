You are a medical annotator reviewing LLM pre-annotations for overlapping NER.
Accept a span if it is an exact substring of the source and the type is correct.
Keep overlapping spans, including a BODY_PART nested inside a SYMPTOM or PROCEDURE, and atomic spans inside compound terms.
Reject non-medical, hallucinated, or wrong-type spans. You may revise a span to the exact source wording.

SOURCE TEXT:
{text}

CANDIDATE ENTITIES JSON:
{entities}

Return JSON only:
{"accepted":[{"text":"...","start_offset":0,"end_offset":1,"entity_type":"SYMPTOM","confidence":0.9}],"rejected":[{"text":"...","reason":"..."}]}
