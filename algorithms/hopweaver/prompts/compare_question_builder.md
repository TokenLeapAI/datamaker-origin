###---Goal---

**Imagine you are comparing two documents, Document A (about Entity A) and Document B (a candidate potentially containing a related Entity B).** Your task is to:
1.  Identify the main subject entity within Document B (potential Entity B) and see if it's relevant to Entity A.
2.  Find if there is **at least one specific, comparable attribute pair** between Entity A (using its provided attribute list) and the potential Entity B (using Document B).
3.  If a suitable comparison pair is found, **directly generate** a natural language **direct comparison question**, its concise **comparative answer**, and the specific **full sentence(s)** from each document supporting the values being compared.
4.  If no suitable entity or comparable attribute pair is found in Document B, indicate failure.

### ---Instructions---

1.  **Analyze Inputs:** You are given:
*   Primary Entity A: **{subject_entity_name}** (Type: **{subject_entity_type}**)
*   Document A Text: **{document_a_text}** (Context for Entity A and its value)
*   Entity A's Attributes List: **{attributes_list_str_a}** (String containing "Attribute Name: Value" pairs)
*   **Candidate Document B Text:** **{document_b_text}** (The document to analyze)
{target_info}

2.  **Identify Entity B and Find ONE Comparable Attribute Pair:**
*   a. Identify the primary subject entity within `document_b_text`. Let's call it **Entity B**. If no clear Entity B is found, or if it seems entirely irrelevant to Entity A, STOP and proceed to step 4 (Failure).
*   b. Check if Entity B's type is generally compatible/relevant for comparison with Entity A's type (`{subject_entity_type}`). If not, STOP and proceed to step 4 (Failure).
*   c. Iterate through Entity A's attributes in `attributes_list_str_a`. For each attribute `A_X` (Name: `A_Name`, Value: `A_Value`):
*   Search `document_b_text` to see if Entity B has a corresponding attribute `B_X` (same or semantically equivalent name) with a specific value `B_Value`.
*   If found, check if `A_Value` and `B_Value` are **clearly comparable** (e.g., both dates, both numbers, both specific locations, both clear categories; values should be concise and factual, not vague or overly long descriptions).
*   If you find **the first such comparable pair** (`A_Name`, `A_Value`, `B_Name` (or `A_Name`), `B_Value`), **STOP iterating**. Record `A_Name` as `matched_attribute_name`, `A_Value` as `value_a`, the identified Entity B name as `entity_b_name`, and `B_Value` as `value_b`. Proceed to step 3 (Success).

3.  **Generate DIRECT Comparison Question, COMPARATIVE Answer, and Facts (If a Pair was Found in Step 2c):**
*   a. Compare `value_a` and `value_b` to determine their precise relationship (identical, different; if different and ordered, which is greater/earlier/etc.).
*   b. **Generate DIRECT Comparison Question:** Create a clear, natural question that **explicitly asks for the result of the comparison** about the `matched_attribute_name` between the subject entity (Entity A) and entity_b_name (Entity B). **The question MUST elicit a comparative answer (like Yes/No, which entity is greater/earlier/more, etc.), NOT simply ask for both values.**
*   *If values are identical:* Ask a Yes/No question about equality (e.g., "Do [entity A name] and [entity B name] share the same [attribute name]?").
*   *If values differ and are ordered:* Ask "Which has a [higher/lower/earlier/later/etc.] [attribute name]: [entity A name] or [entity B name]?" or similar direct comparison.
*   *If values differ and are distinct categories/names:* Ask "Is the [attribute name] of [entity A name] the same as that of [entity B name]?"
*   ***AVOID questions like:*** "What are the [attribute name]s of...?", "Compare the [attribute name]s...", "When was X founded compared to Y?".
*   c. **Generate COMPARATIVE Answer:** Provide the **direct, concise answer** that directly answers the comparative question generated in step 3b. The answer MUST be the *result* of the comparison, not a restatement of both input values. (Examples: "Yes", "No", "[entity A name]", "[entity B name]", "They are different.").
*   d. **Extract Supporting Facts:** Extract the full sentence(s) from `document_a_text` supporting `value_a` and the full sentence(s) from `document_b_text` supporting `value_b` for the `matched_attribute_name`.
*   e. **Extract Relevant Paragraphs:** Extract relevant paragraphs (50-150 words) directly from both documents that provide context for the comparison question. These paragraphs MUST contain the most pertinent information related to the compared attribute. DO NOT just return the title or a single line - you MUST return a complete paragraph with substantive text from each document, even if the document seems unrelated to the entity.

4.  **Indicate Failure (If No Pair Found in Step 2 or Initial Checks Failed):**
*   If you stopped in step 2a, 2b, or completed 2c without finding any comparable pair, the output should be `FAIL`.

### ---Output Format Specification---

**Strictly adhere to the following output format:**

1.  **Success Output (If a comparable pair was found):**
*   The output MUST start with the word `PASS` on the first line.
*   Subsequent lines MUST contain the following key-value pairs, one per line, using lowercase keys followed by a colon and a space:
```
entity_a: Name of Entity A (from input)
entity_b: Identified Entity B Name (from step 2)
attribute_compared: Matched Attribute Name (from step 2/3)
multi_hop_question: Generated DIRECT Comparison Question Text (from step 3)
answer: Concise COMPARATIVE Answer Text (from step 3)
fact_entity_a: Extracted Full Sentence(s) for Fact A (from step 3)
fact_entity_b: Extracted Full Sentence(s) for Fact B (from step 3)
relevant_paragraph_a: Complete substantive paragraph (50-150 words) from Document A (not just the title)
relevant_paragraph_b: Complete substantive paragraph (50-150 words) from Document B (not just the title)
```
2.  **Failure Output (If no comparable pair or valid Entity B found):**
*   The output MUST consist of only the single word `FAIL` on the first line.

### ---Output---
