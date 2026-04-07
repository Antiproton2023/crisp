# CRISP Testing Documentation

The CRISP library includes a comprehensive test suite of **104 tests** that cover unit logic, integration, and end-to-end pipeline verification. This ensures that the deterministic compression and retrieval layers work reliably across platforms.

---

## 🧪 Test Execution Results

- **Total Tests**: 104
- **Passed**: 104 (100% Success)
- **Failed**: 0
- **Average Total Duration**: ~31 seconds

---

## 🔍 Detailed Test Logic by Module

The suite is divided into several modules, each focusing on a specific part of the 5-step CRISP optimization pipeline.

### 1. `TestCosineSimilarity`
**Purpose**: Validate the lightweight redundancy detection engine used in Step 2 of `downSize()`.
- **Identity**: Confirms identical strings return `1.0`.
- **Disjointedness**: Confirms strings with no common words return `0.0`.
- **Case Insensitivity**: Ensures "Machine" and "machine" are treated as the same word.
- **Symmetry**: Confirms `Sim(A, B) == Sim(B, A)`.
- **Method**: Uses a word-set based Cosine Similarity: `|A ∩ B| / sqrt(|A| * |B|)`.

### 2. `TestExtractContext`
**Purpose**: Verify the "High-Speed" context extraction used by `eatPrompt` and `eatResponse`.
- **Summa Integration**: Checks that `summa` successfully extracts a ~10% snippet of long text using TextRank.
- **Size Constraint**: Ensures output is significantly shorter than input.
- **Fallback Truncation**: Validates that if TextRank fails to find informative breaks (e.g., single-sentence input), the system safely truncates to ~60 characters with an ellipsis.

### 3. `TestDownSize`
**Purpose**: Validate the primary Stage 1 Compression pipeline.
- **Word Count Control**: Heavily verifies that the output word count is consistently **≤ 65%** of the input.
- **Filler Removal**: Specifically tests for the removal of conversational filler like "basically," "literally," and "actually."
- **Redundancy Dedup**: Injects duplicate sentences and verifies that only one copy survives (similarity > 0.9 check).

### 4. `TestStrip`
**Purpose**: Validate Stage 2 rule-based cleanup.
- **Stopword Removal**: Confirms that common tokens (the, is, in, etc.) are removed.
- **Punctuation Stripping**: Ensures non-alphanumeric characters (except spaces) are deleted.
- **Normalization**: Verifies lowercasing and whitespace collapsing.

### 5. `TestMemory`
**Purpose**: Ensure persistence logic is robust and isolated.
- **Dynamic File Creation**: Confirms memory files (e.g., `Pringle.txt`) appear in the `data/` directory.
- **Block Formatting**: Verifies the `[TIMESTAMP] TYPE: SUMMARY:` structure.
- **Namespace Isolation**: Ensures that memory entries for one wrapper name do not leak into another.

### 6. `TestRetriever`
**Purpose**: Validate ChromaDB integration for semantic retrieval.
- **Ranking**: Confirms that the most semantically relevant text is returned at index 0.
- **Top-K Limit**: Ensures `search(top_k=3)` returns at most 3 items.
- **Empty Collection**: Ensures gracefully returning an empty list if nothing has been stored yet.

### 7. `TestUtils`
**Purpose**: Validate helper functions for IDs and stats.
- **Unique IDs**: Confirms `generate_entry_id()` produces unique 16-character hex strings based on the text content to prevent duplicate entries.
- **Token Math**: Verifies character-to-token approximation (4:1 ratio) and reduction percentage calculations.

### 8. `TestFullPipeline`
**Purpose**: Verify the complete end-to-end user workflow.
- **No-LLM Verification**: Runs the entire flow (eatPrompt -> search -> downSize -> strip -> rag -> eatResponse) to prove the system works flawlessly without local Ollama/LLM runtimes.
- **Multi-Turn**: Simulated conversation where memory accumulates and correctly influences subsequent RAG prompts.
- **Size Reduction**: Proves that the final RAG context is significantly smaller than the raw retrieved memory.
