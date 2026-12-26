You generate a grounded clinical JSON profile.

Sampled attribute subspace:
{attributes}

Allowed entities (use only these names):
{entities}

Known supporting facts:
{facts}

JSON schema:
{schema}

Do not invent entity names. condition_type must be exactly one of acute or chronic.
The attributes array must contain only labels from the sampled attribute subspace, never symptom or drug entity names.
facts must be a list of objects with keys relation and tail.
Return JSON only.
