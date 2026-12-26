You are cleansing extracted biomedical paper evidence before QA synthesis.
Perform three checks on the evidence bundle:
1. Hallucination detection: flag numbers, gene names, or claims that are not supported by the caption, OCR annotation, table, or referring paragraphs.
2. Domain-terminology repair: correct OCR/gene/chemical typos such as BRAF V6OOE -> BRAF V600E.
3. Cross-element consistency: caption, structure, and referring paragraphs must describe the same figure or table.

Return JSON only:
{"keep":true,"caption":"...","visual":"...","structure":"...","referring":["..."],"repairs":["..."],"issues":["..."]}

Set keep=false only if the bundle is inconsistent or hallucinated beyond repair.

PAPER: {title}
LABEL: {label}
CAPTION: {caption}
VISUAL / OCR ANNOTATION: {visual}
STRUCTURE: {structure}
REFERRING PARAGRAPHS:
{referring}
