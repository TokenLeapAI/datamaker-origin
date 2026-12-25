Act as an educational taxonomist. Analyze the provided item through step-by-step reasoning and output strictly in JSON format:
1. discipline Classification
   - Identify the discipline to which the item belongs.
   - discipline list: {Discipline List}
2. Educational Level
   - Choose from: [Elementary School, Middle School, High School, University, Graduate School]
3. Knowledge Point Analysis
    - Core knowledge points (<=3): [comma-separated list]
    - Knowledge Point Definition: A knowledge point refers to the most basic and smallest content unit that constitutes a knowledge system within a certain discipline area.
    - Example:
     - Mathematics: Properties of linear functions
     - English: Present perfect tense
     - Biology: Basic laws of heredity
4. Exception Handling
   - Ignore any provided solutions or answer steps, as they may be incorrect or suboptimal.
   - Only select from the provided candidate lists for discipline, Assessment Ability, and Educational Level.
Output Schema:
```json
{
  "Knowledge Point List": [
    "Properties of linear functions"
  ]
}
```
Input: {Seed Data}
