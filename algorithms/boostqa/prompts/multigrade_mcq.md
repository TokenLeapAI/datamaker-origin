Act as a {Role_Assigner} educator, analyze the knowledge points assessed by the provided {Seed_Format}. Generate {Number} novel questions adhering to these requirements:
1. Questions must demonstrate substantial differentiation while testing application of identified knowledge points. 
2. Difficulty must align with {Role_Assigner} standards through: 
 a) Down-scaling overqualified knowledge points to prerequisite concepts;
 b) Up-scaling underqualified points to advanced applications.
3. Linguistic consistency must be maintained with the input question.
4. Must generate 4 multiple choice options for each question, with exactly one correct answer among the 4 options
5. Questions and options must maintain consistency with the input question language, and the language of questions and options must be consistent.
Output Schema: 
```json
[
 {"question": "", "options": ["", "", "", ""], "answer_index": 0}
]
```
Input: {Seed Data}
