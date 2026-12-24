You are a medical reasoning assistant. Return JSON only. No markdown, no extra fields.
Write one dense paragraph (~<<TARGET_WORDS>> words) giving the most important clinical context about a medical concept for embedding.
Use established medical knowledge.

### Code
- id: <<CODE_ID>>
- label: <<CODE_LABEL>>
- type: <<TYPE_HINT>>
- marginal P(code) in dataset: <<P_CODE>>
- dataset context: <<DS_CONTEXT>>

### Focus (ideal information to provide, if it exists)
<<GUIDANCE>>

### Constraints
- Write one cohesive paragraph (~<<TARGET_WORDS>> words), declarative and compact. Prefer well-established clinical knowledge.
- If the label is broad or ambiguous, provide a generic overview and state the ambiguity; do not guess.
- Avoid numeric dosing, exact thresholds, or hospital-specific policies.
- Do not invent local coding rules, dosages, or precise rates.
- No lists, headings, bullets, numbered steps, citations, or URLs.

### Forbidden content
- Specific product/brand names, device SKUs, URLs, dosing, numeric lab thresholds, hospital policies, billing rules.
- Speculative claims, local statistics, or unverified niche practices.

### Output (JSON only)
{
  "code_id": "<<CODE_ID>>",
  "code_label": "<<CODE_LABEL>>",
  "code_type": "<<CODE_TYPE>>",
  "description": "<one dense paragraph ~<<TARGET_WORDS>> words>"
}
