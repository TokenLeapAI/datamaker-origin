# When to use

Synthesizing stepwise SFT and RL supervision for agentic textual-graph retrieval with Explore / Choose / Finish actions.

Fits when you have textual knowledge-graph triples plus MetaQA-style QA seeds, and the training target is SFT step instances plus rule-based stepwise RL rewards. Typical inputs are movie-style knowledge graphs and seed questions whose answer-consistent trajectories you want refined into shorter golden subsequences.
