# When to use

Medical concept KG construction when you have visit-level diagnosis, medication, and procedure codes and want type-constrained, evidence-grounded edges plus short node descriptions.

Fits when the input is structured EHR code sequences rather than free-text notes, and the product is a text-attributed graph for later representation learning. Typical inputs are CCS / ATC coded visits you want filtered by co-occurrence and next-visit statistics before LLM relation induction.
