# When to use

Warm-up data selection when you have a large unlabeled pool and a small target-task sample, and you want a cheap top-k subset that sits closer to the target distribution.

Fits when you can represent both sides as text rows and a later pre-fine-tune will consume the kept JSONL. Typical inputs are open unlabeled corpora (web, wiki, papers) plus a few dozen or thousand target-domain examples.
