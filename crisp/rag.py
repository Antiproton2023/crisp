"""
rag.py — Prompt builder for Retrieval Augmented Generation.

Responsibilities:
- Inject compressed context into a structured prompt template
- Return a final prompt string ready for the main LLM
"""

RAG_TEMPLATE = """\
User query: {prompt}

---
Additional compressed context from conversation memory:
{context}

(Use the provided context only if it helps answer the query clearly.)\
"""


def build_prompt(prompt: str, context: str) -> str:
    """
    Build a RAG-enhanced prompt by injecting compressed context.

    Args:
        prompt:  The user's original query.
        context: The compressed context retrieved from memory.

    Returns:
        A formatted prompt string ready to send to the main LLM.
    """
    if not context.strip():
        # No relevant context — send the prompt directly
        print("[CRISP:rag] No context available. Sending prompt directly.")
        return prompt

    rag_prompt = RAG_TEMPLATE.format(context=context, prompt=prompt)
    print(
        f"[CRISP:rag] Built RAG prompt: {len(rag_prompt)} chars "
        f"(context={len(context)}, prompt={len(prompt)})"
    )
    return rag_prompt
