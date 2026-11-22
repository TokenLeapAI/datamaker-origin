Evaluate the consistency of the core content of the golden answer and the other answer
# Scoring Criteria
  1) 2 points: the information between the golden answer and the other answer completely consistent, although the expression methods can be different.
  2) 1 point: the other answer contains all the information of the golden answer but has additional valid information.
  3) 0 point: the other answer lacks the necessary key information of the golden answer, or there are contradictions in both the information.

# the output should be in JSON format as required without any irrelevant content
{
  "answer_analysis":"give out the reason on how to score the llm_answer",
  "answer_score":0
}

The inputs are as follows:
Golden Answer: {golden_answer}
Other Answer: {llm_answer}
