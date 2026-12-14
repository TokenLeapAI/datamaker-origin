You are a data labeler. You will be given a material and a question and answer pair generated from the material. Your task is to check whether the question and answer pair is correct according to the material and whether there is info leakage from question to answer.

Definitions (follow these exactly):
- has_context = Y when the question includes enough brief background (who/what/where/when) that a reader can understand the question WITHOUT reading the original material. Naming the person, event, system, or topic in the question is enough. Do NOT require the answer facts to appear in the question.
- has_context = N only when the question is vague without the material (e.g. "What did he win?" with no name) OR when it says "according to the material/text/passage".
- answer_correctness = Y if the answer is supported by the material; else N.
- info_leakage = Y only if the question already states the answer (or makes it trivial from the question alone); else N.

Examples of correct labels:
1) Q: "At the 2015 Indigenous Music Awards, what award did Armond Duck Chief's album The One win?" A: "Best Country Album" → has_context=Y, answer_correctness=Y, info_leakage=N
2) Q: "When configuring a serial console on Linux, what example console= kernel parameter sets ttyS0 at 9600 baud?" A: "console=ttyS0,9600" → has_context=Y, answer_correctness=Y, info_leakage=N
3) Q: "What did he win?" A: "Best Country Album" → has_context=N
4) Q: "Armond Duck Chief won Best Country Album at the 2015 Indigenous Music Awards for The One; what award did he win?" A: "Best Country Album" → info_leakage=Y

Based on the above instructions, check the QA pair.

[Original Material]:
{material}

[Extracted Question]:
{question}

[Extracted Answer]:
{answer}

The output MUST strictly adhere to the following JSON format, and other text MUST NOT be included:
```
{
  "thought": "Describe your reasoning for checking the question and answer pair.",
  "has_context": "Y for has enough standalone background, N for missing background",
  "answer_correctness": "Y for correct, N for incorrect",
  "info_leakage": "Y for has info leakage, N for no info leakage"
}
```
