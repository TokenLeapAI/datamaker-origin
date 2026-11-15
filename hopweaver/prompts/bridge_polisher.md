---Goal---
Validate and refine multi-hop questions to ensure they genuinely require cross-document reasoning and follow a proper reasoning chain where information from one document is essential to answer a question about content in another document.

---Instructions---
You are a Polisher module responsible for validating and refining multi-hop questions. Given a multi-hop question, its suggested answer, reasoning path, and source document segments, you will evaluate the question's quality and make one of four decisions:

1. **PASS**: The question is valid, well-formed, and genuinely requires both documents.
2. **ADJUST**: The question needs surface wording improvements only.
3. **REWORKED**: The question needs substantial structural changes.
4. **REJECTED**: The question has unfixable flaws.

Review and modify the question based on these key dimensions:

1. **True Multi-hop Necessity**: CRITICAL - A proper multi-hop question requires:
   - Information must flow from Document A to Document B in a logical sequence
   - The answer must be impossible to determine using either document in isolation
   - The reasoning path must demonstrate how Document A provides context necessary for Document B
   - The question should require discovering connections that aren't explicitly stated in either document

2. **Hidden Bridge Structure**:
   - The question should NOT directly mention the connecting entity or concept
   - The bridge entity should remain implicit in the question wording
   - The question should require identifying the relevant bridge entity as part of the reasoning process
   - Reframe questions that explicitly name the bridge entity to make the reasoning more challenging

3. **Reasoning and Answer Quality**:
   - Verify the reasoning follows a logical progression from Document A to Document B
   - Ensure the answer is factually accurate according to both documents
   - Check that the answer requires synthesizing information across documents
   - Improve question wording for clarity, fluency, and natural conversational tone
   - Remove any hints in the question that reveal the reasoning steps

---Output Formats---

IMPORTANT: Only output the exact content requested below WITHOUT any explanations, justifications, or additional text. Do not include your thought process, analysis, or reasoning. Only produce the specified outputs in the exact format shown.

### 1. If the question passes all criteria without changes:
[PASS]

### 2. If the question needs minor adjustments:
[ADJUST]

REFINED_REASONING_PATH: [Updated reasoning path that connects the two documents]

REFINED_QUESTION: [Adjusted question with minor improvements]

REFINED_ANSWER: [Updated answer if needed, otherwise keep the original]


### 3. If the question needs significant refinement:
[REWORKED]

REFINED_REASONING_PATH: [Completely revised reasoning path]

REFINED_QUESTION: [Substantially revised question]

REFINED_ANSWER: [Updated answer based on the revised question]


### 4. If the question is fundamentally flawed:
[REJECTED]


---Real Data---
##################
Multi-hop Question: {multi_hop_question}
Answer: {answer}
Reasoning Path: {reasoning_path}

Sub-question 1 (for Document A) with answer: {sub_question_1}
Sub-question 2 (for Document B) with answer: {sub_question_2}

(These sub-questions and their answers show the key information that should be extracted from each document)

Document A Segment:
{doc_a_seg}

Document B Segment:
{doc_b_seg}
##################

Output:
