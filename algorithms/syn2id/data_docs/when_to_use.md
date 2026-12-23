# When to use

Domain-specific generative retrieval when you want Context2ID / Query2ID SFT plus preference pairs with hard negatives.

Fits when you have domain corpus documents with optional metadata, and the training target is Stage-1 generative-retrieval SFT and Stage-2 preference data. Typical inputs are MultiHop-RAG-style news or domain pages you want chunked, labeled with keyword semantic identifiers, and mined for difficult queries and hard negatives.
