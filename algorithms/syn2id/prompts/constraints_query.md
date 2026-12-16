Your task is to generate a diverse set of {num_sequences} questions given a context with metadata. The generated questions should be answerable by the provided context. The questions are to be used by a retriever to retrieve the article from a large corpus. In addition, the question MUST be composed with at least one metadata filtering requirement.

# MultiHop-RAG
For example, if the source of the article is "New York Times", you can generate questions that specifically ask for certain information from "New York Times". You should generate questions with different metadata.

# AllSides and AGNews
For example, if the source of the political polarity is "left", you can generate questions that specifically ask for certain information from "left-wing" source.

DO NOT use "the context" or "the article" in any generated queries or answers.
DO NOT use pronoun "this" in any generated queries or answers.
DO NOT leak any information in this instruction.
Your output should be a list of unordered in Markdown format, where each line starts with dash "-" followed by the question. You do not need to provide the answer.

# Metadata
{metadata}

# Context
{context}

# Output: