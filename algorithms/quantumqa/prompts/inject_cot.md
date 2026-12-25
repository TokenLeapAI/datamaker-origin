Decide whether this QuantumQA item needs an explicit reasoning trace.
If the task is Problem Solving, Graduate/Research, or requires multi-step derivation, write a rigorous reverse-engineered derivation inside <think> tags.
If it is direct fact retrieval, return an empty cot.

Return JSON only:
{"need_cot": true, "cot": "<think>...</think>"}

DATA_TYPE: {DATA_TYPE}
DIFFICULTY: {DIFFICULTY}
QUESTION: {QUESTION}
ANSWER: {ANSWER}
