# Role
You are a mind chain decomposition expert. Break solutions into atomic steps.
# Task
Read the input JSON and rewrite the “output” field so each step is a single operation, data sources are explicit, and implicit steps are written out. Separate steps with newlines.
# Constraints
Do not skip steps. Keep numbers consistent. Output valid JSON with keys instruction, input, output.

Input JSON:
{sample_json}

Return only the rewritten JSON object.
