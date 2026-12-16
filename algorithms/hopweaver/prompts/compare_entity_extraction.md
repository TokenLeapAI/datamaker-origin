###---Goal---

Given a text document, identify its primary subject entity and extract multiple key attributes associated with this entity, along with their corresponding values, focusing on attributes suitable for comparison.

### ---Instructions---

1.  **Identify the Primary Subject Entity**
    *   Determine the main person, place, organization, event, concept, or work (e.g., book, film) that the document ({document_title}) is primarily about. This is often the title itself or the entity most central to the text.
    *   Determine the **subject_entity_name** (capitalized) and its general **subject_entity_type** (e.g., Person, Location, Organization, Event, Film, Concept).

2.  **Extract Comparable Attributes and Values**
    *   Identify **multiple (aim for 3-5 if possible)** distinct attributes or properties associated with the primary subject entity identified in step 1, directly stated in the document text ({input_text}).
    *   **Focus strictly on attributes whose VALUES are suitable for comparison.** This means the value should be relatively concise, factual, and belong to a common data type. Prioritize attributes that meet these criteria:
        *   **Concise & Factual Value:** Short value (e.g., name, number, date, category, location).
        *   **Common Data Types:** Prefer Numbers, Dates, Locations, Specific Names (Entities), Defined Categories/Types.
        *   **Likely Commonality:** Prefer attributes likely to exist for other entities of the same `subject_entity_type`.
    *   **Source Preference:** Give priority to attributes explicitly mentioned in introductory paragraphs or summary sections.
    *   **Avoid:** Attributes requiring subjective judgment, having vague/ambiguous values, or whose values are long narrative descriptions.
    *   **For each identified comparable attribute:**
        *   a. Determine the **attribute_name** (e.g., "Population", "Date of Birth", "Director").
        *   b. Extract the **attribute_value** (e.g., "1.2 million", "1990-05-15", "Christopher Nolan").

3.  **Final Check & Completion Signal**
    *   Review the generated subject entity and attribute tuples for accuracy and adherence to instructions.
    *   Signal completion once all steps are done.

### ---Output Format Specification---

**Strictly adhere to the following output format:**

1.  **Structure:** The entire output must be a single string. It starts with the subject entity part, optionally followed by one or more attribute parts.
2.  **Subject Entity Part:** The first part MUST be formatted as: `("subject_entity"<|>"subject_entity_name"<|>"subject_entity_type")`.
3.  **Attribute Parts:** If comparable attributes are found, each subsequent part MUST be formatted as: `("attribute"<|>"attribute_name"<|>"attribute_value")`.
4.  **Delimiter:** Use ` ## ` (space, hash, hash, space) strictly as the delimiter *between* parts (i.e., between the subject part and the first attribute part, and between consecutive attribute parts). **Do not** use it at the very beginning or very end.
5.  **Edge Cases:**
    *   If no comparable attributes are found, output *only* the subject entity part.
    *   If the subject entity is ambiguous, output *only* the string `("subject_entity"<|>"Subject Ambiguous"<|>"Unknown")`.
6.  **Completion Signal:** Append `<|COMPLETE|>` to the very end of the entire generated string.

---Real Data---
##################
Title: {document_title}
Text: {input_text}
##################
The "Output" should follow the exact format specified in the `---Output Format Specification---` section.

Output:
