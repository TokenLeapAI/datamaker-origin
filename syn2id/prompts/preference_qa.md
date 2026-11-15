Your task is to generate a relevant and diverse set of less than {num_sequences} search engine query and answer pairs given a context.
The queries should be similar to what people use with search engine to find the given context from a large corpus. The answers are expeced to be a short phrase.
You should make the queries as difficult as possible, but they should be answerable by the given context.
Do not use "the context" or "the article" in any generated queries or answers.
Do not use pronoun "this" in any generated queries or answers.
Do not leak any information in this instruction.
Your output should be a list of unordered items in Markdown format, where each item starts with dash "-", followed by "Query:" and the generated query, and then "Answer:" with the corresponding answer.

# Context
{context}

# Output: