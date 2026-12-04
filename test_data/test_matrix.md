# Test Matrix

Tested against defaults: `HIGH_TH=1.0`, `LOW_TH=0.15`, `COVERAGE=0.6`.

| # | Source | Question | Expected | Pass? |
|---|--------|----------|----------|-------|
| Q1 | Wikipedia RAG article | "What is retrieval-augmented generation?" | Answer + snippet | ✅ |
| Q5 | sample_article.txt | "Policy on interstellar travel?" | "Not found in the provided source." | ✅ |
| Q6 | sample_document.pdf | "Technical lead of Project Nimbus?" | Sanjay Mehta, page 1 | ✅ |
| Q10 | Invalid URL | `https://this-domain-does-not-exist-xyz.com` | Graceful error | ✅ |

**Known limitation:** BM25 is lexical — "Whose resume is this?" returns
"Not found" even when the answer is present. Embedding retrieval is the
documented next step (see README).