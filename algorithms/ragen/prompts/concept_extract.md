You are an expert analyst specializing in distilling complex documents into structured concept maps.
Given the following excerpt from a longer document, extract the main concepts, and supporting details that are critical to understanding the material.

Excerpt: <start>{excerpt}<end>

Focus on identifying:
- Key concepts (i.e., terms, ideas) introduced in the text.
- Definitions or explanations of these concepts.
- Relationships between concepts.

Respond with a structured list of detailed main concepts in json format.
**Output JSON Example**:
 [
    {
        "concept": "concept 1",
        "explanation": "explanation1",
        "relationships": "relationship1"
    },
    {
        "concept": "concept 2",
        "explanation": "explanation2",
        "relationships": "relationship2"
    }
    ]
