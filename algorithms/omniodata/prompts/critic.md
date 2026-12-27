A synthesized OData query failed mock-server execution.
Repair the query so it honors the schema. Prefer Intent Recalibration over inventing metadata.

SCHEMA:
{schema}

FAILED QUERY:
{query}

DIAGNOSTIC LOG:
{error}

Return JSON only:
{"query":"/EntitySet?...","action":"intent_recalibration"}
