Generate task-aware biomedical questions from this paper evidence.
Use the skill category as a reasoning cue only. Do not copy benchmark questions.
Ground every question in the supplied caption, structure, and referring paragraphs.

PAPER: {title}
CATEGORY: {category}
CATEGORY CUE: {cue}
EVIDENCE LABEL: {label}
CAPTION: {caption}
STRUCTURE: {structure}
REFERRING:
{referring}

Return two distinct questions when the evidence supports it.
Return JSON only:
{"questions":[{"question":"...","category":"{category}"}]}
