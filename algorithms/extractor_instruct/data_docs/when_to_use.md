# When to use

Instruction synthesis for AI-paper QA agents when you want AirQA-style examples plus ReAct tool-use ShareGPT trajectories.

Fits when you have a paper corpus with metadata and processed sections / tables / formulas / chunks, and the training target is agent instruction data rather than continued-pretraining text. Typical inputs are AI research papers whose tables, formulas, and passages can ground Explorer questions, Tracker evaluators, and Actor Retrieve / Query / Answer trajectories. A separate grading CLI scores predictions with AirQA’s 19 instance-level evaluators.
