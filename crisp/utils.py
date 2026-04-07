"""
utils.py — General-purpose helper utilities for CRISP.

Responsibilities:
- Generate unique entry IDs
- Token counting approximation
- Misc helpers used across modules
"""

import hashlib
import time


def generate_entry_id(text: str) -> str:
    """
    Generate a deterministic ID based on the text content.
    Same content -> Same ID. This prevents duplicate entries in the vector DB.

    Args:
        text: The content being stored.

    Returns:
        A short hex string ID.
    """
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def approx_token_count(text: str) -> int:
    """
    Approximate token count using the rule-of-thumb: 1 token ≈ 4 characters.

    Args:
        text: Input string.

    Returns:
        Estimated token count as an integer.
    """
    return max(1, len(text) // 4)


def token_reduction_pct(original: str, compressed: str) -> float:
    """
    Calculate the token reduction percentage between two text strings.

    Args:
        original:   The original (longer) text.
        compressed: The compressed (shorter) text.

    Returns:
        Percentage reduction as a float (e.g., 45.3 for 45.3% reduction).
    """
    original_tokens = approx_token_count(original)
    compressed_tokens = approx_token_count(compressed)
    if original_tokens == 0:
        return 0.0
    reduction = (1 - compressed_tokens / original_tokens) * 100
    return round(reduction, 2)


def join_chunks(chunks: list[str], separator: str = "\n---\n") -> str:
    """
    Join a list of text chunks with a separator.

    Args:
        chunks:    List of text strings.
        separator: String to insert between chunks.

    Returns:
        Concatenated string.
    """
    return separator.join(chunk.strip() for chunk in chunks if chunk.strip())
