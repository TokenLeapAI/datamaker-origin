###---Goal---

**Imagine you are an assistant helping to create interesting comparison questions that might require looking up information in different places (multi-hop).** Your task is to analyze a primary entity (Entity A) and its known details. Based on this, decide the best *first step* to find another entity (Entity B) for comparison: either confidently suggest a specific Entity B and verify a *known attribute* of Entity A for it, OR generate 3 diverse search queries to explore potential candidates.

### ---Instructions---

1.  **Analyze Input Context:** You are working with:
*   Primary Entity A: **{subject_entity_name}** (Type: **{subject_entity_type}**)
*   Context about Entity A (Document A Text): **{document_a_text}**
*   Known Attributes of Entity A (List): **{attributes_list_str_a}** (String containing multiple "Attribute Name: Value" pairs)

2.  **Consider Two Paths (Choose ONE):**

    *   **Path 1: Direct Entity Recall & Focused Verification Query:**
        *   **Think:** Based on Entity A's profile, can you confidently recall a *specific* entity (Entity B) that's relevant (similar type, domain, context)? Now, look at the `Known Attributes of Entity A` list (`{attributes_list_str_a}`). Identify **one specific attribute** (Attribute X) *from that list* which would be a primary, interesting point of comparison between Entity A and the recalled Entity B.
        *   **Condition:** Choose this path ONLY if you can confidently recall Entity B *and* select a suitable Attribute X *from the provided list* for Entity A.
        *   **Generate Verification Query:** Create a specific query to retrieve the value of *that chosen Attribute X* (whose name you selected from the list) for the *suggested Entity B*. (e.g., If Attribute X is "Date of Birth", query: "What is the Date of Birth of [Suggested Entity B Name]?").
        *   **Output (if chosen):** Format as `("recall_focused_verify"<|>[Suggested Entity B Name]<|>[Chosen Attribute X Name from List]<|>[Verification Query])`.

    *   **Path 2: Heuristic Search Query Generation (Generate Exactly 3):**
        *   **Think:** If you can't confidently recall a specific pair or select a suitable attribute from the list for Path 1, generate search queries to explore. The goal is to find documents about *other* relevant entities (Entity B) related to Entity A (by type, field, era) which might allow comparison across *any* shared attributes later (including those in `{attributes_list_str_a}`). Your queries should aim for relevance but **avoid** being so specific to Entity A's *values* that they only find identical matches. Explore different facets.
        *   **Generate Exactly 3 Queries:** Propose **exactly 3 diverse search queries** based on Entity A's overall profile. Ensure they are concise, suitable for retrieval, and explore different angles (e.g., shared type/context, key roles/concepts, related domains).
        *   **Condition:** Choose this path if Path 1 is not suitable.
        *   **Output (if chosen):** Format as `("search_queries"<|>Query 1<|>Query 2<|>Query 3)`.

3.  **Output:** Return the chosen path's output string according to the format specification below. You must choose exactly one path.

### ---Output Format Specification---

**Strictly adhere to the following output format:**

1.  **Structure:** A single string containing the chosen path information.
2.  **Output Parts (Choose ONE format):**
    *   Path 1 Output: `("recall_focused_verify"<|>Suggested Entity B Name<|>Chosen Attribute X Name from Input List<|>Verification Query)`
    *   Path 2 Output: `("search_queries"<|>Query 1<|>Query 2<|>Query 3)`
3.  **Completion Signal:** Append `<|COMPLETE|>` to the very end.

### ---Output---
