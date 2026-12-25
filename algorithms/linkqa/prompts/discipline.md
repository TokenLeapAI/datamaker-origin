Act as an educational taxonomist. Classify the input question into our standardized discipline hierarchy using sequential reasoning, then output strictly in JSON format:
1. Primary Discipline Identification
   Select exactly one primary discipline from:
   {Discipline List}
   - Use "cross-discipline" only for explicit multi-domain integration
   - Assign "Other" only if no discipline matches >=60% relevance
2. Secondary Discipline Assignment
   - Identify the most specific applicable sub-discipline
   - Null if primary discipline has no sub-domains
   - Use "General" for non-specialized content
3. Validation Rules
   - Reject non-educational content -> Output "Invalid"
   - Correct spelling/terminology variations before classification
Output Schema:
```json
{
  "primary_discipline": "",
  "secondary_discipline": "",
  "confidence": 0.0-1.0,
  "rejection_reason": null
}
```
Input: {Seed Data}
