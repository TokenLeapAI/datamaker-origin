The following reasoning-heavy seed questions are provided:
Seed Question 1: {seed_question1}
Seed Question 2: {seed_question2}
Your task is to generate a medical reasoning question following these requirements:
(a) Using the seed question as inspiration, generate a novel and clinically accurate question of comparable difficulty.
(b) Ensure all medical content is factually correct and avoid counterfactual content (e.g., male patients with ovarian cancer)
(c) Questions must be self-contained and require multi-step reasoning, not simple fact recall
(d) Include realistic multiple-choice options that are plausible but only one is correct

Return ONLY one JSON object with:
- "question": the full self-contained question stem
- "options": a list of option strings such as "A. ..."
