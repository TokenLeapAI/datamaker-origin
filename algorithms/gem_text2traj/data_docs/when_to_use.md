# When to use

Tool-use SFT data synthesis when you have procedural text and want multi-turn trajectories with invented tools, rather than rolling out a fixed API catalog.

Fits when source passages describe operational steps, you can spend several LLM calls per kept text, and the training target is agent dialogues with tool schemas. Typical inputs are how-to pages, troubleshooting notes, or other unstructured workflow text.
