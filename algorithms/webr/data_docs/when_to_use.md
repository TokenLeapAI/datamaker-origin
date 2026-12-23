# When to use

Instruction-tuning data from scratch when you want dual Web-as-Instruction / Web-as-Response reconstruction of raw web pages.

Fits when you have raw web documents, and the training target is chat-format SFT instruction pairs merged at about WI:WR 2:1. Typical inputs are raw webpages you want assigned WI / WR categories, persona-conditioned, rewritten or rolled out, quality-filtered, and MinHash-deduped on requests.
