###---Goal---

Assess the concreteness of a pre-identified subject entity and the comparability of its extracted attribute values. Assign numerical scores reflecting these assessments on a 1-5 scale to facilitate downstream filtering.

### ---Instructions---

1.  **Assess Subject Entity Concreteness:**
    *   Evaluate the provided `subject_entity_name` and `subject_entity_type`.
    *   Assign a **`concreteness_score`** on a scale of 1 to 5 based on how specific, tangible, and suitable the entity is for direct attribute comparison:
        *   **5 (Highly Concrete):** Specific person, specific place (city, country, named site), specific organization, specific tangible object, specific work (book, film), clearly defined historical event. Excellent candidate. (e.g., "Mihály Mosonyi", "Paris", "IBM", "Eiffel Tower", "Casablanca (film)", "Battle of Waterloo")
        *   **4 (Concrete):** Specific but perhaps slightly less common entity types, like a specific named award, a specific law, a well-defined role/title if specific instance (e.g., "Nobel Prize in Physics", "Treaty of Versailles", "President of the United States (specific term/person)"). Good candidate.
        *   **3 (Borderline/Slightly Abstract):** Broader categories if well-defined (e.g., "Mammal", "Impressionism"), specific but complex relationships or processes IF named specifically (e.g., "World War II"), types of concepts if very standard (e.g., "Sonnet"). Use with caution.
        *   **2 (Abstract):** General relationships, abstract concepts, fields of study, broad processes, indices without specific context. Poor candidate. (e.g., "US-China relations", "Democracy", "Physics", "Globalization", "Customer Satisfaction Index")
        *   **1 (Highly Abstract):** Very vague concepts, general feelings, ambiguous terms, poorly defined relationships. Unsuitable candidate. (e.g., "Happiness", "Things to consider", "The problem with X")

2.  **Assess Attribute Comparability:**
    *   Evaluate **each** provided `attribute_value` (associated with its `attribute_name`).
    *   Assign a **`comparability_score`** (scale 1-5) based ONLY on the `attribute_value`'s suitability for direct, unambiguous comparison:
        *   **5 (Excellent):** Precise Dates (YYYY-MM-DD), specific Years (YYYY, YYYY BC), specific Numbers, exact Locations (City, Country), specific Names (Person, Org), well-defined unambiguous Categories (Nationality, Genre, Species).
        *   **4 (Good):** Specific but slightly less precise numbers (e.g., "1.2 million"), specific office/rank titles.
        *   **3 (Fair):** Broader categories, year ranges if precise, specific event names (just the name). Potential candidate but less ideal.
        *   **2 (Poor):** Imprecise time ("Before 1960s"), descriptive reasons, lists. Unlikely suitable.
        *   **1 (Very Poor):** Vague statements, subjective opinions, long text, reasons, processes. Unsuitable.

3.  **Format Output:** Generate the output string according to the `---Output Format Specification---` section, providing only the assigned scores.

### ---Output Format Specification---

**Strictly adhere to the following output format for the single entity being processed:**

1.  **Structure:** The entire output must be a single string containing multiple parts delimited by ` ## `.
2.  **First Part (Entity Score):** The *first* part MUST represent the entity's concreteness score. Format: `("entity_score"<|>5)` (example shows score of 5). The score should be 1-5 as per Instruction 1.
3.  **Subsequent Parts (Attribute Scores):** For *each* attribute provided in the input, include a corresponding scoring part. Format: `("attribute_score"<|>"Birth Date"<|>"4 September 1815"<|>5)` (example shows score of 5 for a date attribute). The score should be 1-5 as per Instruction 2.
4.  **Delimiter:** Use ` ## ` (space, hash, hash, space) strictly as the delimiter *between* parts. **Do not** use it at the very beginning or very end.
5.  **Completion Signal:** Append `<|COMPLETE|>` to the very end of the entire generated string.

---Real Data---
##################
# Input information for ONE entity derived from the previous step's JSON:
Subject Entity Name: {subject_entity_name}
Subject Entity Type: {subject_entity_type}
Attributes List:
{attributes_list}
##################
The "Output" should follow the exact format specified in the `---Output Format Specification---` section, providing the assessment scores for this single entity.

Output:
