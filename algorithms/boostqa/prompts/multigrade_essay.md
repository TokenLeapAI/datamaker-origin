Act as a {Role_Assigner} educator, analyze the knowledge points assessed by the provided {Seed_Format}. Generate {Number} novel questions adhering to these requirements:
1. Questions must demonstrate substantial differentiation while testing application of identified knowledge points. 
2. Difficulty must align with {Role_Assigner} standards through: 
 a) Down-scaling overqualified knowledge points to prerequisite concepts;
 b) Up-scaling underqualified points to advanced applications.
3. Linguistic consistency must be maintained with the input question.
4. The question type should be open-ended questions, and generate solution steps/process and final correct answers for each question. 
Output Schema: 
```json
[
 {"question": "", "solution": "", "final_answer": ""}
]
```
Input: {Seed Data}
