"""
compressor.py — Two-stage text compression for CRISP.

Stage 1 — downSize(): TextRank-based extraction + optimization (~65% of input)
Stage 2 — strip():    Rule-based stripping (stopwords, punctuation, whitespace)
"""

import re
import math
from summa.summarizer import summarize


# Lightweight filler words for rule-based compression
FILLER_WORDS = {
    "very", "really", "basically", "just", "actually", 
    "literally", "simply", "possibly", "maybe", "kind of", 
    "sort of", "definitely", "absolutely", "extremely"
}

# Stage 2 STOPWORDS
STOPWORDS = {"the", "is", "a", "an", "and", "of", "to", "in", "for", "on", "it", "was", "with", "by"}


def calculate_cosine_similarity(s1: str, s2: str) -> float:
    """Computes a simple word-set-based cosine similarity between two sentences."""
    words1 = set(re.findall(r"\w+", s1.lower()))
    words2 = set(re.findall(r"\w+", s2.lower()))
    if not words1 or not words2:
        return 0.0
    common = words1.intersection(words2)
    # Cosine distance for sets: |A & B| / sqrt(|A| * |B|)
    return len(common) / (math.sqrt(len(words1)) * math.sqrt(len(words2)))


def extract_context(text: str) -> str:
    """
    Lightweight context extraction.
    Target: output is <10% of input size. 
    Uses summa with a small ratio, or first sentence as fallback.
    """
    if not text.strip():
        return text
    
    try:
        # Extraction via TextRank (ratio=0.1)
        extracted = summarize(text, ratio=0.1)
        if extracted:
            extracted = re.sub(r"\s+", " ", extracted).strip()
            return extracted
    except Exception:
        pass
    
    # Fallback: First sentence (up to 50-60 chars)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    first_sentence = sentences[0].strip()
    if len(first_sentence) > 60:
        first_sentence = first_sentence[:57] + "..."
    return first_sentence


def downSize(text: str) -> str:
    """
    Stage 1: TextRank-based semantic compression.
    Replaces Ollama with a lightweight, deterministic pipeline.
    """
    if not text.strip():
        return text

    original_words = text.split()
    target_word_count = int(len(original_words) * 0.65)

    # 1. TextRank Summarization (Extraction)
    try:
        summarized = summarize(text, ratio=0.65, split=True)
    except Exception as e:
        print(f"[CRISP:compressor] Summa failure: {e}")
        summarized = []

    # 5. Fallback Handling (Applied if extraction fails or returns empty)
    if not summarized:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        result_sentences = []
        current_words = 0
        for s in sentences:
            s_words = len(s.split())
            if current_words + s_words <= target_word_count:
                result_sentences.append(s)
                current_words += s_words
            else:
                break
        
        if not result_sentences:
            return " ".join(original_words[:target_word_count])
        return " ".join(result_sentences)

    # 2. Redundancy Removal (Similarity threshold > 0.9)
    unique_sentences = []
    for s in summarized:
        s = s.strip()
        if not s: continue
        is_redundant = False
        for seen in unique_sentences:
            if calculate_cosine_similarity(s, seen) > 0.9:
                is_redundant = True
                break
        if not is_redundant:
            unique_sentences.append(s)

    # 3. Sentence Compression (Rule-Based)
    compressed_sentences = []
    for sentence in unique_sentences:
        # Remove filler words
        words = sentence.split()
        words = [w for w in words if re.sub(r'[^\w]', '', w.lower()) not in FILLER_WORDS]
        sentence = " ".join(words)

        # Normalize whitespace and punctuation spacing
        sentence = re.sub(r"\s+", " ", sentence).strip()
        sentence = re.sub(r"\s([,.!?;:])", r"\1", sentence) # Remove space before punctuation

        compressed_sentences.append(sentence)

    result = " ".join(compressed_sentences)

    # 4. Size Enforcement (Deterministic Word Count Control)
    result_words = result.split()
    if len(result_words) > target_word_count:
        result = " ".join(result_words[:target_word_count])

    print(f"[CRISP:compressor] downSize: {len(text)} → {len(result)} chars")
    return result


def strip(text: str) -> str:
    """
    Stage 2: Rule-based stripping.
    Lowercase, remove punctuation, remove stopwords, collapse whitespace.
    """
    if not text.strip():
        return text

    original_len = len(text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip()

    print(f"[CRISP:compressor] strip: {original_len} → {len(text)} chars")
    return text
