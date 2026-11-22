You need to extract the content_identifier from the document. Here's how:
1. Identify the main subject/noun phrase that the document is about
2. This should typically be:
- Proper nouns (names, titles)
- Specific technical terms
- Unique identifiers in the document

Examples:
{
    "question": "What is the third movie in the Avatar series?",
    "content_identifier": "Avatar series"
}

Return JSON format with key "content_identifier"

Document:
{input}
