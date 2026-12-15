# CS-250 DSA Project: Search Engine Requirements

Build an advanced search engine based on ideas from *"The Anatomy of a Large-Scale Hypertextual Web Search Engine"*.

## 1. Dataset

- **45,000–150,000** items (articles, webpages, emails, etc.)
- Median item has **at least 100 words** of text
- **At least 2 metadata fields** (e.g. date, score, category) used in ranking
- Dataset license must be followed
- Banned datasets, along with their subsets and derivatives: Massive Scholarly Dataset, Medium Articles, Global News, The Movies Dataset, All the News, Spotify, GitHub Repositories, Popular Blog Post, Enron Email, Wikipedia, NELA-GT (2022 or older), CORD-19, S2ORC / Semantic Scholar datasets

## 2. Features

1. **Lexicon:** every word in the dataset, each with a unique ID, stored in files.
2. **Forward Index:** document → words, stored in files (used to build the inverted index).
3. **Inverted Index:** word → documents, stored in files.
   > No databases for index data. Files only.
4. **Single-Word Search:** returns relevant results.
5. **Multi-Word Search:** returns documents containing all query words, not necessarily next to each other.
6. **Semantic Search:** handles synonyms and similar concepts. Pre-trained Word2Vec / GloVe / FastText embeddings are allowed, but you must write the matching logic yourself. No LLMs or transformer embeddings.
7. **Autocomplete:** 3–5 suggestions within **100 ms** of each keystroke (Trie recommended).
8. **Ranking:** based on frequency, position and metadata weights. PageRank is not required.
9. **Barrels:** split the inverted index into barrels and load only the ones a query needs, never the whole index.
10. **Dynamic Content Addition:** new documents are indexed and ranked automatically. They can be added as a **JSON file**, a **plain text file**, or **manually through the UI**.

## 3. Performance

| Metric | Target |
|---|---|
| Single-word query | < 500 ms |
| 5-word query | < 1.5 s |
| RAM (< 100k docs) | ≤ 2 GB |
| RAM (> 100k docs) | ≤ 4 GB |
| New document indexing | < 1 min |

- No significant slowdown as the query gets longer or the dataset gets bigger
- Embeddings count toward the RAM limit
- Index updates must not block searches

## 4. User Interface

A modern, responsive web or desktop app with:

- a clean search page
- a live autocomplete dropdown
- pagination
- a simple page for adding new content

## 5. Deployment

- Deployed online with a public URL (AWS, Azure, Render, Railway, etc.)
- The online demo can use a subset of the data, but full-scale performance must be shown locally at the viva

## 6. Git

- At least **20 meaningful commits**, with clear messages
- Every team member has commits
- Regular pushes throughout the project

## 7. Grading (25 marks)

| Criteria | Marks |
|---|---|
| Single-word search | 3 |
| Multi-word search | 3 |
| Lexicon, forward index, inverted index | 2 |
| Barrels | 2 |
| Ranking | 2 |
| Document addition (JSON, text, manual) | 2 |
| Semantic search | 1.5 |
| Autocomplete (< 100 ms) | 1.5 |
| Professional UI | 1.5 |
| Git usage | 1.5 |
| Query performance | 1 |
| Memory limits | 1 |
| Indexing within 1 minute | 1 |
| Deployment | 1 |
| Code quality | 1 |
| **Bonus:** field visit data | +2 |