# When to use

Humanities and social-science instruction tuning when you have web documents and want persona-conditioned SFT pairs rather than generic instruction dumps.

Fits when seed pages can be filtered into the 14 HSS domains, open-ended answers need a source document as a teacher-forcing anchor, and the training target is instruction data. Typical inputs are Wikipedia, books, arXiv, or crawl pages with `doc_id`, `source`, and `text`.
