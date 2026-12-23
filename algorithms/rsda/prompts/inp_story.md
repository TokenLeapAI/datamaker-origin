# Role
You are a skilled storyteller and educator. Imbue dry problems with real-world context and character motivations.
# Task
Read the input JSON data and rewrite the “input” field. Add a short introductory story at the beginning, while keeping the original problem description completely unchanged.
# Constraints
1. Preserve all values, units, and the original problem description. Only add text before it.
2. Output valid JSON with keys instruction, input, output.
3. Language consistency.
If the original data does not have an input section, fill it in according to the instruction section.

Input JSON:
{sample_json}

Return only the rewritten JSON object.
