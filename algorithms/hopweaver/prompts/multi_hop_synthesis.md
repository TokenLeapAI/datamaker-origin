---Goal---
Synthesize a concise, natural multi-hop question that requires reasoning across two documents, connecting two sub-questions into a single logical inquiry.

---Instructions---
- FIRST, check if Answer 1 (from the first sub-question) is included in the text of the second sub-question. If it is NOT included, return "NONE" as the result and explain that the bridge entity wasn't properly utilized in the second question.
- Review the analysis and sub-questions to trace the full reasoning chain, identifying the bridge entity and unique information from each document.
- Create a single multi-hop question that:
  - Is ONE cohesive question, not multiple questions combined or concatenated
  - Requires distinct information from both Document A and Document B to answer
  - Reads naturally as a coherent, conversational question
  - Cannot be fully answered using only one document
  - Follows the reasoning path of the sub-questions, using the bridge entity from Sub-question 1's answer to link to Sub-question 2's information
  - Is clear, concise, and free of ambiguity
  - Doesn't explicitly mention the bridge entity or intermediate reasoning steps (these should be discovered through reasoning)
- If the two sub-questions cannot be combined into a valid multi-hop question that meets all the above criteria, return "NONE" as the result with a brief explanation of why.
- Ensure:
  - The answer matches Answer 2 from the sub-questions
  - The reasoning path integrates the unique contributions of both documents, as outlined in the analysis

Format your output exactly as follows:

<!-- If sub-questions cannot be combined into a valid multi-hop question -->
NONE
Reason: [Brief explanation why a valid multi-hop question cannot be created]

<!-- If a valid multi-hop question can be created -->
MULTI-HOP QUESTION: [Your synthesized question]

ANSWER:
[The final answer, matching Answer 2]

REASONING PATH:
[Step-by-step explanation of the multi-hop process, showing how each document contributes]

SOURCES:
[Document A and Document B, specifying their roles]

---Real Data---
##################
ANALYSIS:
{analysis}

SUB-QUESTIONS:
{sub_questions}
##################

Output:
