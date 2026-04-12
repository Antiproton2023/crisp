# Compressed Retrieval & Intelligent Semantic Processing Documentation — Detailed Logic & Workflow

## 📖 Introduction to CRISP Logic

CRISP is an optimization layer between a raw user prompt and a Large Language Model (LLM) API. It ensures that the LLM is only given the **most semantically dense** facts from previous history, cutting raw conversational noise by over 95%.

Unlike other RAG (Retrieval-Augmented Generation) systems, CRISP provides **deterministic compression**. It does not use an expensive, slow LLM to summarize; it uses **TextRank** to identify core sentences, making it incredibly fast and cost-effective.

---

## 🛠️ The 5-Step Optimization Pipeline

CRISP operates through a sequential pipeline designed to maximize "information-per-token."

### 1. `eatPrompt(prompt)` — Context Extraction (Edit : run after SemanticSeacrh to prevent it giving back swallowed prompt as context) 
When a user speaks, CRISP immediately processes the text to extract its essence.
- **Goal**: Summarize input to **<10%** of its original characters.
- **Method**: Uses the `summa` library to apply TextRank sentence scoring.
- **Outcome**: The summary is appended to a local `.txt` file and indexed into a `ChromaDB` collection.

### 2. `semanticSearch(prompt, top_k=5)` — Selective Retrieval
Identifies the most relevant facts from history.
- **Goal**: Retrieve the top-K semantically related summaries.
- **Method**: Embeds the query using the `all-MiniLM-L6-v2` (384-dimensional) model and performs a cosine-distance search in ChromaDB.
- **Benefit**: By searching over *summaries* instead of raw text, accuracy is significantly improved.

### 3. `downSize(context)` — Semantic Compression
Reduces the retrieved blocks of text into their densest form.
- **Extraction**: Re-applies TextRank to identify the most "central" sentences across the retrieved chunks.
- **Deduplication**: Runs a word-set **Cosine Similarity** check between sentences. If similarity > 0.9, duplicates are eliminated.
- **Filler Removal**: Strips conversational words like "basically," "actually," and "literally."
- **Word-Count Capping**: Strictly enforces a 65% word-count limit to prevent context window bloat.

### 4. `strip(text)` — Density Optimization
The final pass for maximum token efficiency.
- **Action**: Lowercases all text, removes standard English stopwords (`the`, `is`, `a`, etc.), and strips punctuation.
- **Result**: A dense "keyword-style" string that LLMs can still perfectly understand, but uses 40-50% fewer tokens.

### 5. `rag(prompt, context)` — Final Injection
Injects the ultra-dense context into a streamlined RAG prompt:
```text
User query: {prompt}

---
Additional compressed context from conversation memory:
{context}

(Use the provided context only if it helps answer the query clearly.)
```

---

## 🏗️ Core API Reference

| Method | Description | Target Reduction |
|---|---|---|
| `CRISP.wrapper(name)` | Initializes isolated memory and vector DB for a given name. | N/A |
| `eatPrompt(text)` | Summarizes and logs user input to history/vector DB. | 90% |
| `eatResponse(text)` | Summarizes and logs assistant's response to history. | 90% |
| `semanticSearch(q, k)` | Pulls top-K relevant facts from ChromaDB. | N/A |
| `downSize(text)` | Semantic deduplication and filler removal. | 35% |
| `strip(text)` | Stopword and punctuation stripping for density. | 40% |
| `ingest(large_text)` | Bulk-load massive datasets (100k+ chars) by chunking. | 90% |
| `reindex()` | Synchronizes the vector DB with manual changes to `.txt` files. | N/A |

---

## 📈 Real-World Performance Example

Processing a messy, repetitive **30,000+ character** meeting transcript dataset with 20 speakers results in the following:

- **Input History**: ~30,672 characters (filled with "uh", "um", "so basically", etc.)
- **CRISP Processing**: Semantic retrieval of pricing facts, deduplication, and stripping.
- **Output Context**: **422 characters**.
- **Net History Reduction**: **98.6%**.
- **Final LLM Response**: Precise extraction of the 3 pricing tiers and discount decisions with zero hallucinations.

You can run this demo yourself by executing:
```bash
python example_usage.py
```
*(Requires a GROQ_API_KEY or other compatible API key in your environment.)*
