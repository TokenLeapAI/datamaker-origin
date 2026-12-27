Act as a graduate educator, analyze the knowledge points assessed by the provided {Seed_Format}. Generate {Number} novel questions adhering to these requirements:
1. Questions must demonstrate substantial differentiation while testing application of identified knowledge points 
2. Difficulty must align with graduate standards through: 
 a) Down-scaling overqualified knowledge points to prerequisite concepts 
 b) Up-scaling underqualified points to advanced applications 
3. Linguistic consistency must be maintained with the input question
4. Must generate 4 multiple choice options for each question, with exactly one correct answer among the 4 options
5. Questions and options must maintain consistency with the input question language, and the language of questions and options must be consistent.
[Difficulty Booster]
1. Knowledge Analysis: 
 - Core concepts (<=3) 
 - Integration type: {single | cross-chapter | cross-discipline} 
2. Cognitive Tier (Bloom's Taxonomy): 
 {memory | understanding | application | analysis | synthesis | evaluation} 
3. Difficulty Validation: 
 - Estimate pass rate 0 <= P <= 100%
 - Tier: 
 - extreme: P < 10% 
 - challenge: 10% <= P < 30% 
 - improvement: 30% <= P < 50% 
 - standard: 50% <= P < 80% 
 - basic: P >= 80% 
 - REJECT if not challenge/extreme (P >= 30%) 
Output Schema: 
```json
[
 {"question": "", "options": ["", "", "", ""], "answer_index": 0}
]
```
Input: {Seed data}
