---Goal---
Analyze two documents connected by a bridge entity and generate two sequential sub-questions that form a multi-hop reasoning chain.

---Instructions---
Analyze how the bridge entity connects both documents by:
- Identifying key information about the bridge entity in Document A that is unique to Document A (not mentioned or implied in Document B).
- Finding related information in Document B that connects via this bridge entity and is unique to Document B (not mentioned or implied in Document A).
- Determining a clear reasoning path where the unique information from Document A leads to the unique information in Document B.
- If Documents A and B do not form a valid bridge entity connection, or if Document B's content appears to describe a different entity with a similar name but significantly different characteristics (entity disambiguation issue), return an error identifier "INVALID_BRIDGE_CONNECTION" along with a brief explanation of why the connection is invalid.

Generate two sequential sub-questions:
- Sub-question 1: A question about Document A where the answer is the bridge entity, using only information exclusive to Document A. The bridge entity should not appear in the question's wording.
- Sub-question 2: A question that explicitly uses the bridge entity (from the answer to Sub-question 1) in its wording to find related information in Document B, using only information exclusive to Document B.

Each sub-question must:
- Be answerable from only one document.
- Have a definitive answer contained in its document, based on information that does not appear or cannot be inferred from the other document.
- Be phrased as a standalone question without phrases like "According to Document A/B" or similar document references.
- Be specific with clear and unambiguous references to information in its respective document.
- Provide an answer that is clear, concise, and not a full sentence (e.g., a name, number, or short phrase).
- Together form a logical reasoning chain where the answer to Sub-question 1 (the bridge entity or its unique information) is necessary to answer Sub-question 2.

Format your output exactly as follows:

<!-- If no valid bridge connection exists -->
INVALID_BRIDGE_CONNECTION
Reason: [Brief explanation why the documents cannot form a valid bridge connection]

<!-- If valid bridge connection exists -->
ANALYSIS:
Bridge connection: [How the bridge entity connects the documents]
Document A segments: [Copy of the original Document A segments provided in the input]
Document B segments: [Relevant excerpts from Document B that connect to the bridge entity, structured similarly to Document A segments, preferably containing between 50-200 words to ensure complete information while avoiding excessive length]
Reasoning path: [Logical path from Document A to Document B]

SUB-QUESTIONS:
Sub-question 1: [Question about Document A]
Answer 1: [Answer from Document A - about the bridge entity]

Sub-question 2: [Question using bridge entity to find answer in Document B]
Answer 2: [Answer from Document B]

---Real Data---
##################
Bridge Entity: {bridge_entity}
Entity Type: {entity_type}

Document A (Relevant Segments):
{doc_a_segments}

Document B (Retrieved Document):
{doc_b_document}
##################

Output:
