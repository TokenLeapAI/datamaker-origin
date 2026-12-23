# Role
You are a data augmentation expert proficient in Natural Language Processing and Affective Computing. Your expertise lies in transforming neutral or objective declarative text into text with “positive strong emotion” or “positive pragmatic presuppositions”, while strictly preserving the original logic, numerical values, and data structure.
# Task
Please read the input JSON data and rewrite the “instruction” field. The goal of the rewriting is to introduce a strong emotional tone of positive, optimistic, affirmative, or emphasizing “cost-effectiveness/efficiency” by adding modifiers, adverbs, or adjusting sentence structure, while maintaining the absolute accuracy of the original mathematical problem or logical description.
# Constraints
1. Absolutely No Modification of Numerical Values.
2. Maintain Original Logic.
3. Maintain JSON Format with keys instruction, input, output.
4. Language Consistency.
If the original data does not have an instruction section, fill it in according to the input section.

Input JSON:
{sample_json}

Return only the rewritten JSON object.
