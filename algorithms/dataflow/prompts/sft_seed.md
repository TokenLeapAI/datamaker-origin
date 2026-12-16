You are tasked with creating high-quality SFT data for LLM training.
Please generate one question based on the provided context, focusing on diversity, relevance, and clarity.

Requirements:
1. Generate exactly one distinct and well-formed question.
2. The question must be based on the context and include enough background for clarity.
3. Output must follow this JSON format:
{
    "instruction": "QUESTION",
    "output": "ANSWER"
}

Now, based on the following context, please generate one question:

{content}
