Validate the soundness of this synthesized multi-hop medical question using the full chain context. Check that each hop follows from the previous medical relation and that the answer matches the end of the chain.

Question: {question}
Answer: {answer}
Chain: {chain}
Evidence summaries:
{summaries}

Return JSON: {"sound": true, "reason": "..."}
