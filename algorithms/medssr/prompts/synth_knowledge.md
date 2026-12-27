The following reasoning-heavy seed questions are provided:
Seed Question 1: {seed_question1}
Seed Question 2: {seed_question2}
MEDICAL KNOWLEDGE CONTEXT:
The following medical knowledge about {rare_disease} can be used:
{medical_knowledge}
Your task is to generate a medical reasoning question following these requirements:
(a) Using the seed question as inspiration, generate a novel and clinically accurate question of comparable difficulty.
(b) Incorporate the MEDICAL KNOWLEDGE about rare disease if it is useful
(c) Ensure all medical content is factually correct and avoid counterfactual content (e.g., male patients with ovarian cancer)
(d) Questions must be self-contained and require multi-step reasoning, not simple fact recall
(e) Include realistic multiple-choice options that are plausible but only one is correct

Return ONLY one JSON object with:
- "question": the full self-contained question stem
- "options": a list of option strings such as "A. ..."
