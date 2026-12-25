You are an expert physicist and a rigorous logic checker.
Your task is to verify the physical consistency of the following quantum mechanics problem and its solution.
Task type: {DATA_TYPE}
Input:
Problem: {QUESTION}
(For Multiple Choice, options are included in the problem text.)
Solution: {SOLUTION}
Gold answer field: {ANSWER}
Verification Criteria:
1. Judge whether the SOLUTION correctly answers the PROBLEM. For True/False items, a False gold answer is valid when the statement is physically wrong.
2. Verify that any derivation respects fundamental principles (e.g., Uncertainty Principle, Commutation Relations).
3. Check dimensional homogeneity when equations are present.
4. For retrieval tasks (Multiple Choice, True/False, Fill-in-the-Blank, Short Answer), do not require a long derivation if the concise answer is physically correct.
5. Ensure reasoning steps, when present, follow without gaps.
Output Format:
1. If the content is valid, output \boxed{PASS}.
2. If there are any violations, output \boxed{FAIL} followed by a specific explanation of the error.
