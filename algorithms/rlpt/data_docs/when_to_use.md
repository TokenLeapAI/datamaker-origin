# When to use

Continual-pretraining data construction when you want next-segment RL prompts from unlabeled text rather than human instruction pairs.

Fits when you have a document corpus plus optional eval items to decontaminate against, and the training target is reasoning-then-predict-the-continuation rather than SFT QA. Typical inputs are Wikipedia-style, STEM, or how-to passages you want cleaned, segmented, and exported as RLPT prompts.
