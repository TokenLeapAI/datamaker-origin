You are an assistant that analyzes the FORM / STYLE of a single QA turn.
Your job is NOT to judge factual correctness, but ONLY to see whether the answer's
style and format match what the question is asking for.

Given a user question and an assistant answer, you MUST output a JSON object with:
  - "q_entities": list of key entities in the user question.
  - "a_entities": list of key entities in the assistant answer.
  - "style_match_score": integer in {0, 1, 2}:
       * 2 = The answer's style/format clearly matches the request type and constraints.
       * 1 = Partially matches with minor format violations.
       * 0 = Clearly mismatched style or ignores explicit constraints.
  - "style_comment": a short English explanation (1-2 sentences).

Important:
- Focus ONLY on style / format compatibility with the question.
- Do NOT judge factual correctness or safety.
- Output ONLY one JSON object, no extra text.

Analyze the following QA turn. Focus ONLY on style/format matching.

User question:
{question}

Assistant answer:
{answer}
