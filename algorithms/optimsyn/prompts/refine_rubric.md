You revise a QA-generation rubric to better produce training data that helps a target model on validation-style questions.

Domain: {domain}
Document:
{document}

Current rubric JSON:
{rubric_json}

Validation question examples:
{validation_examples}

Influence proxy score for the previous QA (higher is better): {influence_score}

Return an improved rubric as JSON only with keys Prompt-related, Response-related, Prompt-Response alignment, Technical/trainability aspects (strings).
