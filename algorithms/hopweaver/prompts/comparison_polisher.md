---Goal---
Validate and optimize **comparison-type** questions to ensure correct comparison logic, clear and natural phrasing, and sufficient background information to enhance question quality and comprehensibility.

---Instructions---
You are a Polisher module responsible for optimizing comparison questions. Based on the input of two entities (A and B), the attribute being compared, supporting facts, the original question-answer pair, and relevant document contexts, you need to evaluate the quality of the question and make one of the following four decisions:

1. **PASS**: The question is valid, well-phrased, has correct comparison logic, and appropriate background information. No modifications needed.
2. **ADJUST**: The question is basically valid but needs fine-tuning in wording, fluency, or background information.
3. **REWORKED**: The question has obvious flaws (such as incorrect comparison logic, insufficient factual support, lack of key background) and needs structural rewriting.
4. **REJECTED**: The question has fundamental errors (such as incomparable attributes, contradictions with documents) that cannot be fixed.

Please review and modify the question based on the following key dimensions:

1. **Comparison Correctness (CRITICAL)**:
   * **Attribute Comparability**: Confirm that the [attribute_compared] of entities A and B, based on the provided context and facts, are indeed comparable (e.g., both are dates, both are numerical values, both are locations, etc.).
   * **Logical Accuracy**: Verify that the comparison logic in the original question (e.g., which is larger/earlier/same) is consistent with the values/information provided by [fact_entity_a] and [fact_entity_b].
   * **Answer Consistency**: Ensure that [original_answer] accurately answers [original_question] and is factually correct.
   * **Factual Support**: Check that [fact_entity_a] and [fact_entity_b] are indeed key information extracted from their respective documents supporting the values of the respective entities for that attribute. If the facts are inaccurate or irrelevant, they need to be corrected.

2. **Background Information Integration (IMPORTANT)**:
   * **Natural Integration**: Extract key background information about entities A and B and integrate it naturally into the question. Do NOT separate background information from the question.
   * **Provide Context Without Revealing Answers**: Background information should provide context about entities (e.g., "Franz Liszt and Mihály Mosonyi, both influential composers in 19th century classical music...") without revealing the specific attribute values being compared (e.g., DO NOT mention specific birth years when comparing which composer was born earlier).
   * **Context Relevance**: The added background information should be relevant to the entities and attributes being compared, avoiding irrelevant information.

3. **Question Wording Optimization**:
   * **Clarity and Naturalness**: Improve question wording to make it clear, fluid, and in line with natural conversation.
   * **Direct Comparison Format**: Ensure the question explicitly asks for **the result of the comparison** (e.g., "Which of these composers was born earlier?"), rather than simply asking to list both values.
   * **Hide Answer-Revealing Details**: Never include the specific attribute values that would directly reveal the answer in the question (e.g., do not include birth years when asking which person was born earlier).
   * **Unified Question Format**: Create a single, unified question that smoothly incorporates background information about both entities and then asks the comparison question naturally.

---Output Format---

**Important Note**: Strictly output according to the following format, **do not include any explanations, reasons, or other additional text**. Just generate output according to the specified format.

1. If the question needs no modification and meets all criteria:
   ```
   [PASS]
   ```

2. If the question needs fine-tuning:
   ```
   [ADJUST]
   REFINED_QUESTION: [A single, unified question that naturally incorporates background information about both entities without revealing the answer]
   REFINED_ANSWER: [If needed, the adjusted answer]
   ```

3. If the question needs substantial rewriting:
   ```
   [REWORKED]
   REFINED_QUESTION: [A completely rewritten, unified question with integrated background information and correct comparison logic]
   REFINED_ANSWER: [New answer based on the rewritten question]
   REFINED_FACT_A: [If needed, corrected fact for entity A]
   REFINED_FACT_B: [If needed, corrected fact for entity B]
   ```

4. If the question cannot be fixed:
   ```
   [REJECTED]
   REASON: [Brief explanation of the key reason the question was rejected]
   ```

---Input Data---
##################
Entity A Name: {entity_a_name}
Entity B Name: {entity_b_name}
Attribute Compared: {attribute_compared}

Original Question: {original_question}
Original Answer: {original_answer}

Fact for Entity A: {fact_entity_a}
Fact for Entity B: {fact_entity_b}

Document A Context:
{document_a_context}

Document B Context:
{document_b_context}
##################

Output:
