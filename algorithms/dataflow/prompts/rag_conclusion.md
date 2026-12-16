# Conclusion Extraction and Relationship Generation Specifications

## I. Input/Output Requirements
**Input**: Any document fragment
**Output**: JSON array where each element contains `conclusion` and `R` fields

## II. Conclusion Extraction Rules
1. **Atomicity** — Each conclusion must be an indivisible basic fact
2. **Verifiability** — Must contain at least one definite identifier (number, name, date)
3. **Citation Integrity** — Keep conclusions self-contained

## III. Relationship (R) Generation Standards
- Structured and operational; usable for database queries or calculations
- Templates: "[Indicator Name]" or "[Indicator] compared to [baseline]"

Output ONLY a JSON array like:
[
  {"conclusion": "...", "R": "..."}
]

The document content to be processed is as follows: {input}
