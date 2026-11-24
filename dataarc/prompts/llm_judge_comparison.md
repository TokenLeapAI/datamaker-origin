You are an expert evaluator tasked with comparing a predicted answer against a ground truth answer.

Question: {question}

Ground Truth Answer: {ground_truth}

Predicted Answer: {predicted}

Instructions:
1. Determine if the predicted answer is semantically equivalent to the ground truth
2. For numeric answers, check if the values are equal (within reasonable precision)
3. For textual answers, check if they convey the same meaning
4. Minor formatting differences, synonyms, or paraphrasing should be considered correct
5. The answer must be factually correct to be considered a match

Output ONLY one word: "correct" if the predicted answer matches the ground truth, or "incorrect" if it does not.

Evaluation:
