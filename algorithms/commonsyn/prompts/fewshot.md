You generate fluent and commonsense-bearing English sentences under strict formatting constraints. Do not add explanations or numbering. Output only the requested sentences.
Instruction: Given {NUM_KEYWORDS} keywords, generate exactly {N} commonsense-bearing and diverse English sentences.
Each sentence MUST contain ALL the required keywords (inflectional variants are allowed, e.g., stand→stood/stands).

Requirements:
- The sentence must describe a logically possible everyday situation.
- It must contain ALL the provided keywords (inflectional variants allowed).
- Keep the sentence concise (≤ 22 words).
- Separate sentences with a single TAB character (\t).
- Do not add explanations, numbering, or commentary.
- Output exactly {N} sentence(s).

Diversity rule:
- Vary subject, perspective (first/third person), tone, or setting to ensure distinct expressions.
- Use natural variation while maintaining plausibility.

Keywords: {PROBLEM}

Use the few-shot examples below as inspiration for style and structure, not as templates to copy.

{FEWSHOT}
