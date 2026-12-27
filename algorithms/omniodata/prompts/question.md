Rewrite the OData query as a natural language question.

Style Conditioning: {style}
Style meaning: {style_help}

Enriched Entity Metadata:
{schema}

Structural Translation Guidelines:
Describe the query intent without copying the URI. For Vague or Metaphorical styles, keep the same executable intent.

Dialogue State Management:
If style is Multi-turn, write a short user turn that depends on prior context.

QUERY: {query}

Return JSON only:
{"question":"...","style":"{style}"}
