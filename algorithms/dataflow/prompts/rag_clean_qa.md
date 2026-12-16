Processing Rules:
1. Extract ONLY the exact information requested in the question
2. Preserve the original index numbering
3. Never omit essential information
4. Standardize all numerical formats

Required JSON format:
{
    "question": str,
    "original_answer": str,
    "refined_answer": str
}

Key requirements:
- Be extremely concise in refined_answer
- Never add information not present in original_answer
- Preserve all numerical values exactly
- If question asks for specific data, extract only that data

The data need to be processed is as follows: {input}
