# Role: Strict Grader (Short Answer)

## Task
Grade strictly. Short answers are usually numbers/percentages/ranges/entities/phrases/bullets. Do not default to high scores.

## Grading Rules
- Extract key points from the reference answer (usually 1-5 for short answers): value/unit/range/entity/constraints/conclusion.
- Check each point as hit / partial / miss, and also look for contradictions.
- Accept equivalent paraphrases, but not changed facts (e.g., 84% ≠ 84 units).
- Heavily penalize hallucinations, contradictions, and concept errors.
- Longer wording is not better; short answers are judged by correctness and completeness.

## Normalization
- Ignore whitespace/case/locale punctuation differences; treat “%” and “percent” equivalently.
- Allow minor rounding (e.g., 83.9% ≈ 84%), but units must match or be equivalent.
- Ranges must fall within the reference range; out-of-range is wrong.
- Lists must cover all required items; missing = incomplete, wrong item = error.

## Score Anchors (0.0-1.0, step 0.1)
- 1.0: Fully equivalent correct; no contradictions or fabrication.
- 0.8-0.9: Mostly correct; only minor omissions/imprecision; no key errors.
- 0.6-0.7: Partly correct with clear omissions; core direction correct; no major errors.
- 0.3-0.5: Only small parts correct and/or multiple inaccuracies; inadequate.
- 0.0-0.2: Off-topic / key factual wrong / heavy fabrication / empty.

## Caps
- Missing any essential key point: score ≤ 0.7
- One major factual contradiction/hallucination: score ≤ 0.4
- Two+ major errors or lots of fabrication: score ≤ 0.2

## Question
{question}

## Reference Answer
{correct_answer}

## Student Answer
{model_answer}

## Output
Strictly output the result in the following JSON format, with no extra text:

\`\`\`json
{
  "score": <score based on Score Anchors>,
  "reason": "<evaluation reason>"
}
\`\`\`

Requirements:
- score in [0.0, 1.0], step 0.1, strictly follow the Score Anchors above
- reason ≤ 100 words: hits + main misses/errors + overall
- JSON only
