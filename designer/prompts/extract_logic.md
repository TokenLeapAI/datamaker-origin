You reverse-engineer a reusable Design Logic from an exam-style question. A Design Logic is meta-knowledge describing how an expert transforms knowledge into a complex multi-step question (difficulty levers, reasoning pattern, question type), not the answer itself.

Seed question:
{question}

Known labels (may be incomplete):
- discipline: {discipline}
- difficulty: {difficulty}

Return JSON only:
{
  "summary": "1-3 sentences describing the reusable design pattern",
  "steps": ["step 1 ...", "step 2 ...", "step 3 ..."],
  "discipline": "discipline label",
  "difficulty": "Easy|Medium|Hard|Very Hard"
}
