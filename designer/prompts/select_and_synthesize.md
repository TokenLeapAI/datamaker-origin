You are given a source document and candidate Design Logics. Select the single best logic for this document, then synthesize a new graduate-level reasoning question that:
- is grounded only in the document's knowledge
- strictly follows the selected Design Logic steps
- is self-contained (do not say "according to the document")
- has a short verifiable final answer

[Document]
{document}

[Candidate Design Logics]
{candidate_logics}

Return JSON only:
{
  "selected_logic_id": "logic_...",
  "rationale": "why this logic fits",
  "question": "the synthesized question"
}
