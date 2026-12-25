Act as an educational assessment expert, analyze the provided question through sequential reasoning and output strictly in JSON format:
1. Knowledge Analysis
   - Core concepts (<=3): [comma-separated list]
   - Integration type: {single-concept | cross-chapter | cross-discipline}
2. Cognitive Tier (Bloom's Taxonomy)
   {memory | understanding | application | analysis | synthesis | evaluation}
3. Difficulty Assessment
   - Estimated pass rate (P) for QS Top 100 university majors: [0-100%]
   - Tier:
     - extreme: P < 10%
     - challenge: 10% <= P < 30%
     - improvement: 30% <= P < 50%
     - standard: 50% <= P < 80%
     - basic: P >= 80%
     - other: invalid inputs
4. Exception Handling
   - Mark "other" for non-questions/unanswerable items
   - Correct minor errors (e.g., missing correct options) before assessment
   - Ignore provided solutions/answers

Output Schema:
```json
{
  "difficulty_tier": "basic|standard|improvement|challenge|extreme|other",
  "rationale": [
    "Involves {N} core knowledge points",
    "Cognitive level: {Bloom's tier}",
    "Estimated pass rate: approximately {XX}% for target cohort"
  ]
}
```
Input: {Seed Data}
