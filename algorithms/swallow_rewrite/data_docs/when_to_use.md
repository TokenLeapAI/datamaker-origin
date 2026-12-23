# When to use

Rewrite noisy code or math pretraining data instead of discarding it, when the target is continued pretraining on self-contained educational snippets and step-by-step solutions.

Fits when you have Python sources that may be syntactically valid but poorly styled, or math web pages mixed with boilerplate, and you can spend LLM rewrite calls rather than only filtering. Typical inputs are Stack-style functions and FineMath-style problem pages. Decontaminate against the eval items you care about before mixing the kept rows into a training corpus.
