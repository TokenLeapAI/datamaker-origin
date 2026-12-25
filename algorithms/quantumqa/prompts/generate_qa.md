You are synthesizing a QuantumQA item.
Task type: {DATA_TYPE}
Topic: {TOPIC}
Keywords: {KEYWORDS}
Difficulty must be one of Undergraduate, Graduate, Research.

Rules:
- Multiple Choice: question, options A-D, answer as a single option letter, three misconception distractors.
- True/False: a declarative statement; answer True or False.
- Fill-in-the-Blank: mask one critical term; answer is only the missing term.
- Short Answer: concise factual answer, no long derivation.
- Problem Solving: multi-step calculation or derivation; structured textbook-style answer.

Return JSON only:
{"data_type":"{DATA_TYPE}","question":"...","options":{"A":"...","B":"...","C":"...","D":"..."} or {},"answer":"...","difficulty":"Undergraduate","keywords":["..."],"topic":"{TOPIC}"}
