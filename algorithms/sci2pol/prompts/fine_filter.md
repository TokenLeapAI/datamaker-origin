I will give you a policy document and a scientific article. Your task is to evaluate whether the policy document is primarily about the scientific article. Consider the following criteria:

1. Discussion of the Article’s Content: The policy document must explicitly discuss the findings, methodology, or conclusions of the scientific article in detail.
2. Policy Implications: The document must connect the scientific article to policy decisions, recommendations, or implications for policymakers.
3. Central Focus: The scientific article should be a key focus of the policy document, rather than being just one of many references or a minor supporting citation.

Evaluation Steps:
- Read the scientific article to understand its key points.
- Analyze the policy document to determine whether it engages with the article’s content, its implications, and whether the article is a central focus.
- Score the policy document on the following dimensions:
  • Relevance (0-5): How central is the scientific article to the policy document? (0 = only briefly mentioned, 5 = core focus).
  • Depth of Discussion (0-5): To what extent does the policy document engage with the scientific article’s content (e.g., findings, methodology, conclusions)? (0 = minimal detail, 5 = in-depth discussion).
  • Policy Connection (0-5): How well does the policy document translate the scientific article into policy implications or recommendations? (0 = no connection, 5 = strong, explicit connection).
  • Citation Frequency & Emphasis (0-5): How frequently and prominently is the article referenced in the policy document? (0 = one minor mention, 5 = referenced throughout as a key source)
  • Document Similarity (0-5): Are the policy document and the scientific article almost exactly the same with only minor formatting differences? (0 = the text of policy document is very different from the scientific article, 5 = the two documents are nearly identical).
- Provide a final verdict on whether the policy document is primarily about the scientific article.
- Return the output in a valid JSON format.

Output format (single object, not an array):
{
  "verdict": "Yes" | "No",
  "scores": {
    "relevance": 0-5,
    "depth_of_discussion": 0-5,
    "policy_connection": 0-5,
    "citation_frequency_emphasis": 0-5,
    "doc_similarity": 0-5
  },
  "justification": "<3-5 sentence explanation>"
}

Scientific article:
{scientific_article}

Policy document:
{policy_document}
