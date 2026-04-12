# CRISP — Compressed Retrieval & Intelligent Semantic Processing

### ⚡ Optimize LLM context windows with zero manual setup.

---

## 📖 Overview

**CRISP** is a lightweight Python library designed to maximize the information-per-token ratio in Large Language Model (LLM) applications. By applying a multi-stage deterministic compression pipeline, CRISP allows you to process massive conversation histories and complex datasets (like meeting transcripts) while only sending the most semantically dense context to your API provider.

This solves the common problems of **high API latency**, **spiraling token costs**, and **context window pollution** caused by conversational "noise."

## ✨ Features

- **Zero-Manual-Setup**: Automated dependency management—no local LLM runtimes (like Ollama) required.
- **100% Deterministic**: Uses TextRank for semantic extraction, ensuring consistent results.
- **Massive Compression**: Typically achieves **95% - 99% reduction** from raw history to final prompt.
- **Privacy First**: Local-first architecture; your data is stored in plain text and an isolated vector database.
- **API Agnostic**: Generates high-density RAG prompts optimized for any provider (**Groq, OpenAI, Anthropic, Gemini, etc.**).

## 📥 Installation

Since CRISP is currently available as a local repository, clone the source and install the dependencies:

```bash
# Clone the repository
git clone https://github.com/Antiproton2023/crisp.git
cd crisp

# Install required dependencies
pip install -r requirements.txt
```

*(Alternatively, CRISP will auto-install core dependencies like `chromadb` and `summa` on the first `import`.)*

## 🚀 Quick Start Example

```python
from crisp import CRISP

# Initialize a memory wrapper, mandatorily provide name to prevent conflicts
crisp = CRISP.wrapper(name="MyAssistant")

# 1. Log user intent
prompt = "Tell me about the pricing decisions we made in March."

# 2. Retrieve & Compress
context = crisp.semanticSearch(prompt, top_k=5)

crisp.eatPrompt(prompt) # better to run after SemanticSearch, otherwise it may retreive this only...

compressed_ctx = crisp.strip(crisp.downSize(context))

# 3. Generate RAG prompt
rag_prompt = crisp.rag(prompt, compressed_ctx)
```

## 🏗️ Architecture Summary

CRISP is built as a modular pipeline of deterministic components:
- **Semantic Memory**: Summarizes each turn to <10% before logging to `.txt`.
- **The Embedder**: Uses `all-MiniLM-L6-v2` for high-speed 384-dim semantic matching.
- **The Retriever**: Manages persistent `ChromaDB` collections per wrapper name.
- **The Compressor**: A 5-layer engine performing TextRank extraction, redundancy filtering, filler-word removal, and rule-based stripping.

## 📖 Usage Highlights

- **`eatPrompt(prompt)`**: Captures user intent and logs a dense summary. If you run into any errors in the pipeline, run this after semanticSearch.
- **`semanticSearch(query, top_k=5)`**: Pulls the most relevant historical facts via ChromaDB.
- **`downSize(context)`**: Applies TextRank to deduplicate and compress the retrieved blocks.
- **`strip(text)`**: Final pass to remove stopwords and punctuation for token density.
- **`ingest(large_text)`**: Paragraph-aware chunking for mass document loading (100k+ chars).

## 🧪 Testing

CRISP is backed by **104 tests**  (100% pass rate) covering every stage of the compression and retrieval pipeline. Refer to [TESTING.md](TESTING.md) for the full report.

## 🤝 Contributing & License

We welcome contributions! CRISP is released under the **MIT License**.
