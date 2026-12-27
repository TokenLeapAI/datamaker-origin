Task Formalization: Generate one executable OData v4 query URI for the given service. The query must use only declared entity sets, properties, and navigation properties.

Schema Definition:
{schema}

Sample Grounding: use literal values from the sample records above.

Dynamic Function Library: comparison eq/ne/gt/ge/lt/le; logical and/or; string contains; $select; $top; $expand; any(); $apply groupby/count when required.

Complexity-Specific Criteria:
{criteria}

Validation Guardrails:
1. Entity set and property names must match metadata.
2. Navigation paths must exist.
3. The query should return a meaningful non-empty result when possible.
4. Use OData URI syntax beginning with /EntitySet.
5. Quote string literals with single quotes.

Return JSON only:
{"query":"/EntitySet?...","complexity":"{complexity}"}
