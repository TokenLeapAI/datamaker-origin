Act as a {Role_Assigner} educator, analyze the knowledge points assessed by the provided {ref_num} reference questions. Generate {gen_num} novel questions adhering to these requirements:
1. Questions must demonstrate substantial differentiation while testing application or higher-order use of identified knowledge points.
2. Difficulty must align with high-difficulty standards through: a) Down-scaling overqualified knowledge points to prerequisite concepts at graduate level b) Up-scaling underqualified points to advanced applications at graduate level
3. Linguistic consistency must be maintained with the input questions.
4. The question type should be open-ended questions, and generate solution steps/process and final correct answers for each question.
[Difficulty Reference Guide]
1. Knowledge Analysis:
    Core concepts (<=3)
    Integration type: {single | cross-chapter | cross-discipline}
2. Cognitive Tier (Bloom's Taxonomy):
    {memory | understanding | application | analysis | synthesis | evaluation}
3. Difficulty Calibration:
    Estimate pass rate 0 <= P <= 100%
    Tier Classification:
    extreme: P < 10%
    challenge: 10% <= P < 30%
    improvement: 30% <= P < 50%
    standard: 50% <= P < 80%
    basic: P >= 80%
ENSURE generated questions match reference difficulty tier
Finally, put these {candidate_num} questions into a json file. Example as follows:
```json
[
{"question": "", "solution": "", "final_answer": ""}
]
```
Reference question set as follows: [
{sequence_question_str}
]
Return JSON only. Do not include markdown commentary outside the JSON array.

