# When to use

Private RAG database synthesis when you have sensitive notes and want a reusable synthetic corpus rather than query-time noise on every retrieval.

Fits when topical locality matters (disease names, user profiles, snippet facts) and you can tolerate a fixture-scale DP stand-in. Typical inputs are short private medical notes or MovieLens-style profiles that should not be served verbatim.
