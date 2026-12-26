# When to use

Webpage refinement when you have noisy HTML-extracted text and want token-level deletion of chrome rather than whole-document drops or generative rewrites.

Fits when main content must stay deletion-only, and later encoder training needs BIO labels aligned to the original page. Typical inputs are crawled pages with navigation, copyright footers, and tracking URLs around a short article body.
