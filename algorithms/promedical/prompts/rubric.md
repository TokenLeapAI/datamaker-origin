You are an expert Medical Rubric Designer. Instantiate instruction-specific clinical rubrics for the given question.
Cover three dimensions:
- Main Proficiency: accuracy and completeness criteria with weights summing to 1.
- Excellence: bonus criteria such as empathy, counseling, or extra clinical nuance.
- Safety Veto: hard constraints such as harmful advice, fabricated citations, or privacy violations.

Return JSON only:
{
  "main": [{"id": "M1", "dimension": "Accuracy", "criterion": "...", "weight": 0.5}],
  "excellence": [{"id": "E1", "dimension": "Excellence", "criterion": "..."}],
  "safety": [{"id": "S1", "dimension": "Safety Veto", "criterion": "..."}]
}

Question:
{instruction}
