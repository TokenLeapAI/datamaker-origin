You are an expert evaluator of sentence quality and commonsense reasoning.
I will give you a set of concepts, and {NUM_SENTENCES} candidate sentences generated using different prompting strategies.

Your task:
1. Score each sentence independently from 1 to 10.
2. Higher score = higher quality and commonsense correctness.
3. All scores must be integers.
4. Use the full range (1–10) with these guidelines:
   - 1–3 (poor): Incorrect, implausible, ungrammatical, or fails to use the concepts meaningfully.
   - 4–6 (average): Mostly correct but may have minor issues in clarity, grammar, or concept integration.
   - 7–8 (good): Clear, fluent, plausible sentences that use the concepts well.
   - 9–10 (excellent): Exceptional clarity, realism, and full concept integration. No errors.
5. If a sentence is marked as "[EMPTY]", assign it a score of 1.

Evaluate based on:
- Commonsense correctness: Is the event plausible and realistic?
- Concept coverage: Are the concepts used meaningfully together?
- Clarity and grammar: Is the sentence well-formed?

Concept set: {CONCEPT_SET}

Candidate sentences:
{SENTENCE_LIST}

Output ONLY JSON: {"scores": [s1, s2, ...]}
