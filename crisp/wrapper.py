"""
wrapper.py — Main CRISP class.

CRISP: Compressed Retrieval & Intelligent Semantic Processing

Acts as the unified interface for the entire pipeline:
  1. eatPrompt()      — log user input, extract context, store in vector DB
  2. semanticSearch() — retrieve relevant past context
  3. downSize()       — LLM-based compression
  4. strip()          — rule-based stripping
  5. rag()            — build RAG prompt
  6. mainLLM()        — call main LLM
  7. eatResponse()    — log assistant response, extract context, store in vector DB
"""

from crisp import memory, retriever, compressor, rag, utils


class CRISP:
    """
    Main CRISP wrapper class.

    Usage:
        crisp = CRISP.wrapper(name="Pringle")
        prompt = input(">>> ")
        crisp.eatPrompt(prompt)
        context = crisp.semanticSearch(prompt)
        condense1 = crisp.downSize(context)
        condense2 = crisp.strip(condense1)
        rag_prompt = crisp.rag(prompt, condense2)

        # Use any external API (Grok, Anthropic, etc.)
        response = my_api.generate(rag_prompt)

        crisp.eatResponse(response)
    """

    def __init__(self, name: str) -> None:
        """
        Initialise CRISP with a named wrapper.

        Args:
            name: The wrapper name. Memory is stored in data/{name}.txt.
        """
        self.name = name
        memory.ensure_memory_file(name)
        print(f"[CRISP] Initialized wrapper '{name}'. Memory: data/{name}.txt")

    @classmethod
    def wrapper(cls, name: str) -> "CRISP":
        """
        Factory method — preferred way to instantiate CRISP.

        Args:
            name: Wrapper name (e.g., "Pringle").

        Returns:
            A new CRISP instance.
        """
        return cls(name)

    # ------------------------------------------------------------------
    # Pipeline Methods
    # ------------------------------------------------------------------

    def eatPrompt(self, prompt: str) -> str:
        """
        Process and log a user prompt.

        - Extracts key context via TextRank (<10% of input)
        - Logs entry to memory file
        - Stores embedding in vector DB

        Args:
            prompt: Raw user input string.

        Returns:
            The extracted summary string.
        """
        print(f"[CRISP] eatPrompt: processing {len(prompt)} chars...")
        summary = compressor.extract_context(prompt)
        entry_id = utils.generate_entry_id(summary)
        memory.append_entry(self.name, "USER", summary)
        retriever.store(self.name, entry_id, summary)
        return summary

    def semanticSearch(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve the most relevant past memory entries for a query.

        Args:
            query: The search query (usually the user's prompt).
            top_k: Number of results to retrieve.

        Returns:
            A single string with retrieved chunks joined by separators.
        """
        chunks = retriever.search(self.name, query, top_k=top_k)
        return utils.join_chunks(chunks)

    def downSize(self, context: str) -> str:
        """
        Stage 1 compression: TextRank-based semantic reduction to ~65%.

        Args:
            context: Text retrieved from semantic search.

        Returns:
            Compressed text string.
        """
        if not context.strip():
            return context
        return compressor.downSize(context)

    def strip(self, text: str) -> str:
        """
        Stage 2 compression: rule-based stripping.

        Removes punctuation, stopwords, and normalises whitespace.

        Args:
            text: Output from downSize().

        Returns:
            Stripped text string.
        """
        if not text.strip():
            return text
        return compressor.strip(text)

    def rag(self, prompt: str, context: str) -> str:
        """
        Build the RAG-enhanced prompt by injecting compressed context.

        Args:
            prompt:  Original user query.
            context: Compressed context from strip().

        Returns:
            Final prompt string ready for the main LLM.
        """
        return rag.build_prompt(prompt, context)

    def eatResponse(self, response: str) -> str:
        """
        Process and log the assistant's response.

        - Extracts key context via TextRank (<10% of input)
        - Logs entry to memory file
        - Stores embedding in vector DB

        Args:
            response: The raw LLM response string.

        Returns:
            The extracted summary string.
        """
        print(f"[CRISP] eatResponse: processing {len(response)} chars...")
        summary = compressor.extract_context(response)
        entry_id = utils.generate_entry_id(summary)
        memory.append_entry(self.name, "SYSTEM", summary)
        retriever.store(self.name, entry_id, summary)
        return summary

    def ingest(self, text: str, chunk_size: int = 5000) -> int:
        """
        Bulk ingest raw text (e.g., a 100k char documentation file).
        Automatically chunks the text to ensure high-quality retrieval.

        Args:
            text: The raw content to ingest into memory.
            chunk_size: Target characters per chunk.

        Returns:
            The number of chunks processed.
        """
        print(f"[CRISP] Ingesting bulk text (length={len(text)})...")
        # Split by paragraphs to avoid mid-sentence cuts
        raw_chunks = text.split("\n\n")
        processed_count = 0
        
        current_chunk = ""
        for rc in raw_chunks:
            if len(current_chunk) + len(rc) < chunk_size:
                current_chunk += rc + "\n\n"
            else:
                if current_chunk:
                    self.eatPrompt(current_chunk.strip())
                    processed_count += 1
                current_chunk = rc + "\n\n"
        
        if current_chunk:
            self.eatPrompt(current_chunk.strip())
            processed_count += 1
            
        print(f"[CRISP] Ingestion complete. Created {processed_count} memory entries.")
        return processed_count

    def reindex(self) -> int:
        """
        Synchronize the vector database with all SUMMARY entries in the .txt file.
        Allows users to manually insert "SUMMARY: <text>" blocks into the log file.

        Returns:
            The number of entries synchronized.
        """
        print(f"[CRISP] Reindexing '{self.name}' from memory file...")
        summaries = memory.read_summaries(self.name)
        for s in summaries:
            entry_id = utils.generate_entry_id(s)
            retriever.store(self.name, entry_id, s)
        print(f"[CRISP] Sync complete. Vector DB updated with {len(summaries)} entries.")
        return len(summaries)
