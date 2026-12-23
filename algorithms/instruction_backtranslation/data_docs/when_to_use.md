# When to use

Instruction-data synthesis when you have a small trusted seed set plus unlabeled human-written text, and you want extra `(instruction, output)` pairs without distilling a stronger teacher’s answers.

Fits when the unlabeled text can serve as the **output** of an instruction, and a cheap 1–5 quality score is enough to drop weak pairs before SFT. Typical inputs are a few dozen seed demonstrations and web or document segments you want to turn into instruction-tuning rows.
