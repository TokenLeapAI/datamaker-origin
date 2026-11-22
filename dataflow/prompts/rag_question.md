Your task is to generate a corresponding question (Q) based on the given task identifier (ID), relationship (R), and answer (A).

Input/Output Specifications:
Input:
- ID: Data source or query scope
- R: Logical relationship for extracting the answer from the data
- A: Known correct answer

Output:
- Must be in strict JSON format: {"Q": "generated question"}
- No explanations or extra fields allowed

Q must satisfy:
1. Be a complete natural language question
2. Allow deriving answer A by applying R after accessing context via ID
3. Self-containment — Questions must be complete and independent
4. Information hiding — Do not reveal specific sources or data paths
5. Single question — Generate only one question per conclusion
6. Language consistency — The language of each question must be the same as the conclusion's language

Only output JSON without additional content.

Data to be Processed:
ID: {identifier}
R: {relation}
A: {conclusion}
