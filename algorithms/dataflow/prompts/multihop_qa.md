Generate professional multi-hop QA from:

Context:
{text}

Strict requirements:
1. Extract exactly 2-3 interrelated facts
2. Question must demonstrate cross-fact reasoning
3. Use this exact JSON structure (include all quotes/braces):
{
    "question": "...",
    "reasoning_steps": [
        {"step": "Must explicitly use Fact 1"},
        {"step": "Must explicitly link Fact 2"}
    ],
    "answer": "...",
    "supporting_facts": ["Verbatim Fact 1", "Verbatim Fact 2"],
    "type": "..."
}
