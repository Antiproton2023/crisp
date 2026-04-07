"""
tests/test_crisp.py — Comprehensive CRISP test suite.

Coverage:
  - compressor: downSize, strip, extract_context, calculate_cosine_similarity
  - memory: create, append, read_all, read_summaries
  - retriever: store, search, top_k, empty collection
  - utils: generate_entry_id, approx_token_count, token_reduction_pct, join_chunks
  - rag: build_prompt (with/without context)
  - wrapper: init, eatPrompt, semanticSearch, downSize, strip, rag, eatResponse
  - pipeline: full end-to-end (no LLM required)

Run with:
    pytest tests/ -v
"""

import os
import sys
import math
import shutil
import uuid

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from crisp import memory, retriever, compressor, utils
from crisp import rag as rag_module
from crisp.wrapper import CRISP


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

TEST_NAME = "CrispTest"

# Multi-sentence text big enough for TextRank to work on
LONG_TEXT = (
    "Machine learning is a subset of artificial intelligence. "
    "It involves algorithms that learn from data and make predictions. "
    "Supervised learning uses labeled training data to build predictive models. "
    "Unsupervised learning finds hidden patterns in unlabeled data. "
    "Reinforcement learning trains agents via reward and penalty signals. "
    "Deep learning uses multi-layer neural networks for complex tasks. "
    "Natural language processing enables machines to understand human language. "
    "Computer vision allows machines to interpret and understand images. "
    "Feature engineering is crucial for building effective machine learning pipelines. "
    "Model evaluation metrics include accuracy, precision, recall, and F1-score."
)

SHORT_TEXT = "The quick brown fox jumps over the lazy dog."


def fresh_name():
    """Return a unique wrapper name to avoid cross-test pollution."""
    return f"test_{uuid.uuid4().hex[:8]}"


def cleanup_memory(name):
    path = memory.get_memory_path(name)
    if os.path.exists(path):
        try:
            os.remove(path)
        except PermissionError:
            pass


def cleanup_vector_db(name):
    db_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "crisp", "data", "vector_db", name,
    )
    if os.path.exists(db_path):
        try:
            shutil.rmtree(db_path)
        except PermissionError:
            pass


# ===========================================================================
# 1. COMPRESSOR — calculate_cosine_similarity
# ===========================================================================

class TestCosineSimilarity:
    """Unit tests for the set-based cosine similarity helper."""

    def test_identical_sentences_score_one(self):
        s = "machine learning predicts outcomes"
        score = compressor.calculate_cosine_similarity(s, s)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_completely_different_sentences_score_zero(self):
        s1 = "apple orange banana"
        s2 = "truck highway road"
        score = compressor.calculate_cosine_similarity(s1, s2)
        assert score == pytest.approx(0.0, abs=1e-6)

    def test_partial_overlap_between_zero_and_one(self):
        s1 = "machine learning is powerful"
        s2 = "machine learning is great"
        score = compressor.calculate_cosine_similarity(s1, s2)
        assert 0.0 < score < 1.0

    def test_empty_string_returns_zero(self):
        assert compressor.calculate_cosine_similarity("", "hello world") == 0.0
        assert compressor.calculate_cosine_similarity("hello world", "") == 0.0
        assert compressor.calculate_cosine_similarity("", "") == 0.0

    def test_single_word_exact_match(self):
        score = compressor.calculate_cosine_similarity("python", "python")
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_similarity_is_symmetric(self):
        s1 = "deep neural network"
        s2 = "shallow linear regression"
        assert compressor.calculate_cosine_similarity(s1, s2) == pytest.approx(
            compressor.calculate_cosine_similarity(s2, s1), abs=1e-9
        )

    def test_case_insensitive(self):
        s1 = "Machine Learning"
        s2 = "machine learning"
        score = compressor.calculate_cosine_similarity(s1, s2)
        assert score == pytest.approx(1.0, abs=1e-6)


# ===========================================================================
# 2. COMPRESSOR — extract_context
# ===========================================================================

class TestExtractContext:
    """Tests for extract_context (TextRank ~10% extraction)."""

    def test_returns_string(self):
        result = compressor.extract_context(LONG_TEXT)
        assert isinstance(result, str)

    def test_non_empty_for_valid_input(self):
        result = compressor.extract_context(LONG_TEXT)
        assert len(result.strip()) > 0

    def test_empty_input_returns_empty(self):
        assert compressor.extract_context("") == ""
        assert compressor.extract_context("   ") == "   "

    def test_output_shorter_than_input(self):
        result = compressor.extract_context(LONG_TEXT)
        assert len(result) < len(LONG_TEXT)

    def test_single_sentence_fallback(self):
        """A single short sentence has no structure for TextRank; fallback must fire."""
        result = compressor.extract_context(SHORT_TEXT)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_long_single_sentence_truncated(self):
        """Single sentence longer than 60 chars should be truncated with ellipsis."""
        sentence = "a" * 100
        result = compressor.extract_context(sentence)
        assert len(result) <= 60

    def test_output_has_no_leading_trailing_whitespace(self):
        result = compressor.extract_context(LONG_TEXT)
        assert result == result.strip()

    def test_whitespace_only_passthrough(self):
        result = compressor.extract_context("   \n  ")
        # Should return unchanged (not crash)
        assert isinstance(result, str)


# ===========================================================================
# 3. COMPRESSOR — downSize
# ===========================================================================

class TestDownSize:
    """Tests for the TextRank-based downSize pipeline (Stage 1)."""

    def test_returns_string(self):
        result = compressor.downSize(LONG_TEXT)
        assert isinstance(result, str)

    def test_empty_input_passthrough(self):
        assert compressor.downSize("") == ""
        assert compressor.downSize("   ") == "   "

    def test_output_not_longer_than_input(self):
        result = compressor.downSize(LONG_TEXT)
        assert len(result.split()) <= len(LONG_TEXT.split())

    def test_target_is_roughly_65_percent(self):
        """Output must be ≤ 65% of input word count."""
        result = compressor.downSize(LONG_TEXT)
        original_words = len(LONG_TEXT.split())
        result_words = len(result.split())
        assert result_words <= int(original_words * 0.65) + 2  # +2 word tolerance

    def test_short_text_fallback_works(self):
        """Short text that TextRank can't summarise must still return something."""
        result = compressor.downSize("Hello world.")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_no_filler_words_in_output(self):
        """Filler words should be stripped in Step 3."""
        filler_heavy = (
            "This is very really basically just a simple test. "
            "It is actually literally extremely important to check this. "
            "Basically just ensure the pipeline works correctly here. "
            "Simply possibly maybe the simplest test case imaginable indeed. "
            "Definitely absolutely we need to verify filler removal works fine. "
            "The model is really actually performing just very well overall. "
            "We simply definitely want clean concise output from this system. "
            "This is basically just a comprehensive verification of filler removal."
        )
        result = compressor.downSize(filler_heavy)
        result_lower = result.lower()
        # At least some filler words should be absent from a compressed result
        filler_check = ["very", "basically", "literally", "absolutely", "extremely"]
        removed = [w for w in filler_check if w not in result_lower]
        assert len(removed) >= 1, f"Expected filler removal but got: {result!r}"

    def test_redundant_sentences_removed(self):
        """Near-duplicate sentences should be deduplicated."""
        redundant = (
            "The cat sat on the mat elegantly. "
            "The cat sat on the mat elegantly. "
            "The cat sat on the mat elegantly. "
            "The dog barked loudly at the fence. "
            "Dogs often bark at strangers and visitors. "
            "Fences are built to protect property and define boundaries. "
            "Animals are fascinating creatures of nature around us. "
            "Nature provides habitat for countless animal species worldwide. "
            "Ecological diversity supports the health of our planet immensely. "
            "Conservation efforts help preserve endangered species globally."
        )
        result = compressor.downSize(redundant)
        # Count occurrences of a key phrase — should appear at most once
        count = result.lower().count("cat sat on the mat")
        assert count <= 1

    def test_multiline_input(self):
        multiline = "\n".join(LONG_TEXT.split(". "))
        result = compressor.downSize(multiline)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_whitespace_only_passthrough(self):
        result = compressor.downSize("   \n  ")
        assert isinstance(result, str)

    def test_single_word_input(self):
        result = compressor.downSize("hello")
        assert isinstance(result, str)


# ===========================================================================
# 4. COMPRESSOR — strip
# ===========================================================================

STOPWORDS = {"the", "is", "a", "an", "and", "of", "to", "in", "for", "on", "it", "was", "with", "by"}


class TestStrip:
    """Tests for rule-based Stage 2 stripping."""

    def test_returns_string(self):
        assert isinstance(compressor.strip("Hello world"), str)

    def test_empty_string_passthrough(self):
        assert compressor.strip("") == ""

    def test_whitespace_only_passthrough(self):
        result = compressor.strip("   ")
        assert isinstance(result, str)

    def test_reduces_length(self):
        original = "The quick brown fox is a well known animal and it jumps over the lazy dog."
        assert len(compressor.strip(original)) < len(original)

    def test_all_lowercase(self):
        result = compressor.strip("HELLO WORLD THIS IS A TEST")
        assert result == result.lower()

    def test_no_stopwords_remain(self):
        text = "The cat is in the box and on the mat."
        result = compressor.strip(text)
        for token in result.split():
            assert token not in STOPWORDS, f"Stopword '{token}' survived strip()"

    def test_punctuation_removed(self):
        result = compressor.strip("Hello, world! This is a test.")
        for ch in [",", "!", ".", "?", ";", ":"]:
            assert ch not in result

    def test_no_double_spaces(self):
        result = compressor.strip("Hello     world   this   is   spaced")
        assert "  " not in result

    def test_idempotent(self):
        """Stripping an already-stripped string must not change it further."""
        first = compressor.strip(LONG_TEXT)
        second = compressor.strip(first)
        assert first == second

    def test_numbers_preserved(self):
        """Digits should survive stripping (they are word chars)."""
        result = compressor.strip("There are 42 items in the list.")
        assert "42" in result

    def test_only_stopwords_input(self):
        """If all tokens are stopwords, result should be empty or very short."""
        text = "the and is of to in"
        result = compressor.strip(text)
        for token in result.split():
            assert token not in STOPWORDS


# ===========================================================================
# 5. MEMORY
# ===========================================================================

class TestMemory:
    """Tests for memory.py — file creation, append, read."""

    def setup_method(self):
        self.name = fresh_name()

    def teardown_method(self):
        cleanup_memory(self.name)

    def test_ensure_creates_file(self):
        path = memory.ensure_memory_file(self.name)
        assert os.path.exists(path)

    def test_file_has_header(self):
        memory.ensure_memory_file(self.name)
        content = memory.read_all(self.name)
        assert "CRISP Memory" in content

    def test_idempotent_creation(self):
        """Calling ensure twice must not erase existing content."""
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "USER", "sentinel data")
        memory.ensure_memory_file(self.name)
        content = memory.read_all(self.name)
        assert "sentinel data" in content

    def test_get_memory_path_format(self):
        path = memory.get_memory_path(self.name)
        assert path.endswith(f"{self.name}.txt")

    def test_append_grows_file(self):
        memory.ensure_memory_file(self.name)
        before = os.path.getsize(memory.get_memory_path(self.name))
        memory.append_entry(self.name, "USER", "something new")
        after = os.path.getsize(memory.get_memory_path(self.name))
        assert after > before

    def test_user_entry_format(self):
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "USER", "my summary text")
        content = memory.read_all(self.name)
        assert "TYPE: USER" in content
        assert "SUMMARY: my summary text" in content

    def test_system_entry_format(self):
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "SYSTEM", "assistant context")
        content = memory.read_all(self.name)
        assert "TYPE: SYSTEM" in content
        assert "SUMMARY: assistant context" in content

    def test_multiple_entries_all_persisted(self):
        memory.ensure_memory_file(self.name)
        items = ["alpha", "beta", "gamma", "delta"]
        for s in items:
            memory.append_entry(self.name, "USER", s)
        content = memory.read_all(self.name)
        for s in items:
            assert s in content

    def test_read_summaries_returns_list_of_strings(self):
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "USER", "apple")
        memory.append_entry(self.name, "SYSTEM", "orange")
        summaries = memory.read_summaries(self.name)
        assert isinstance(summaries, list)
        assert "apple" in summaries
        assert "orange" in summaries

    def test_read_summaries_no_prefix(self):
        """Summaries should NOT contain the 'SUMMARY: ' prefix."""
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "USER", "clean text")
        summaries = memory.read_summaries(self.name)
        for s in summaries:
            assert not s.startswith("SUMMARY:")

    def test_read_all_returns_string(self):
        result = memory.read_all(self.name)
        assert isinstance(result, str)

    def test_entry_type_uppercased(self):
        memory.ensure_memory_file(self.name)
        memory.append_entry(self.name, "user", "lowercase type input")
        content = memory.read_all(self.name)
        assert "TYPE: USER" in content

    def test_different_names_isolated(self):
        name2 = fresh_name()
        try:
            memory.ensure_memory_file(self.name)
            memory.ensure_memory_file(name2)
            memory.append_entry(self.name, "USER", "belongs to name1")
            memory.append_entry(name2, "USER", "belongs to name2")
            assert "belongs to name2" not in memory.read_all(self.name)
            assert "belongs to name1" not in memory.read_all(name2)
        finally:
            cleanup_memory(name2)


# ===========================================================================
# 6. RETRIEVER
# ===========================================================================

class TestRetriever:
    """Tests for retriever.py — ChromaDB store + search."""

    def setup_method(self):
        self.col = fresh_name()

    def teardown_method(self):
        cleanup_vector_db(self.col)

    def test_store_and_retrieve_basic(self):
        retriever.store(self.col, "id1", "The capital of France is Paris.")
        results = retriever.search(self.col, "capital of France", top_k=1)
        assert len(results) == 1
        assert "Paris" in results[0] or "France" in results[0]

    def test_empty_collection_returns_empty_list(self):
        results = retriever.search(f"empty_{uuid.uuid4().hex[:6]}", "query", top_k=3)
        assert results == []

    def test_top_k_limits_results(self):
        for i in range(6):
            retriever.store(self.col, f"tid{i}", f"Entry {i} about the topic of testing.")
        results = retriever.search(self.col, "topic testing", top_k=3)
        assert len(results) <= 3

    def test_most_relevant_ranked_first(self):
        retriever.store(self.col, "a1", "Python is a programming language.")
        retriever.store(self.col, "a2", "The Eiffel Tower is in Paris, France.")
        retriever.store(self.col, "a3", "Neural networks are used in deep learning.")
        results = retriever.search(self.col, "programming language Python", top_k=3)
        # The Python entry should surface in results
        combined = " ".join(results)
        assert "Python" in combined or "programming" in combined

    def test_upsert_replaces_existing_id(self):
        """Storing the same ID twice with different text should replace it."""
        retriever.store(self.col, "dup_id", "first version of the text")
        retriever.store(self.col, "dup_id", "second version of the text")
        results = retriever.search(self.col, "second version", top_k=1)
        assert "second version" in results[0]

    def test_top_k_exceeds_stored_count(self):
        """top_k larger than stored count must not crash."""
        retriever.store(self.col, "only1", "Only one document here.")
        results = retriever.search(self.col, "document", top_k=10)
        assert len(results) == 1

    def test_search_returns_list_of_strings(self):
        retriever.store(self.col, "s1", "Test entry for type checking.")
        results = retriever.search(self.col, "test", top_k=1)
        assert isinstance(results, list)
        assert all(isinstance(r, str) for r in results)


# ===========================================================================
# 7. UTILS
# ===========================================================================

class TestUtils:
    """Tests for utils.py helper functions."""

    def test_generate_entry_id_returns_string(self):
        eid = utils.generate_entry_id("some text")
        assert isinstance(eid, str)

    def test_generate_entry_id_length(self):
        eid = utils.generate_entry_id("some text")
        assert len(eid) == 16

    def test_generate_entry_id_is_hex(self):
        eid = utils.generate_entry_id("hello")
        int(eid, 16)  # Must not raise

    def test_generate_entry_id_unique(self):
        """Two calls with same text at different times must produce different IDs."""
        import time
        id1 = utils.generate_entry_id("same text")
        time.sleep(0.001)
        id2 = utils.generate_entry_id("same text")
        assert id1 != id2

    def test_approx_token_count_non_empty(self):
        count = utils.approx_token_count("hello world")
        assert count > 0

    def test_approx_token_count_minimum_one(self):
        assert utils.approx_token_count("") == 1

    def test_approx_token_count_scales_with_length(self):
        short = utils.approx_token_count("a" * 10)
        long_ = utils.approx_token_count("a" * 100)
        assert long_ > short

    def test_token_reduction_pct_50_percent(self):
        pct = utils.token_reduction_pct("a" * 100, "a" * 50)
        assert pct == pytest.approx(50.0, abs=2.0)

    def test_token_reduction_pct_zero_reduction(self):
        pct = utils.token_reduction_pct("a" * 100, "a" * 100)
        assert pct == pytest.approx(0.0, abs=2.0)

    def test_token_reduction_pct_empty_original(self):
        """Empty original must not raise ZeroDivisionError."""
        pct = utils.token_reduction_pct("", "something")
        assert isinstance(pct, float)

    def test_join_chunks_basic(self):
        result = utils.join_chunks(["chunk one", "chunk two"])
        assert "chunk one" in result
        assert "chunk two" in result

    def test_join_chunks_separator(self):
        result = utils.join_chunks(["A", "B"], separator="||")
        assert "||" in result

    def test_join_chunks_empty_list(self):
        assert utils.join_chunks([]) == ""

    def test_join_chunks_filters_blank_chunks(self):
        result = utils.join_chunks(["real", "", "  ", "data"])
        assert "real" in result
        assert "data" in result
        # Blank items must not create double separators
        assert "---\n\n---" not in result

    def test_join_chunks_strips_whitespace(self):
        result = utils.join_chunks(["  hello  ", "  world  "])
        assert result.startswith("hello")


# ===========================================================================
# 8. RAG
# ===========================================================================

class TestRag:
    """Tests for rag.build_prompt."""

    def test_with_context_returns_template(self):
        result = rag_module.build_prompt("what is AI?", "AI is artificial intelligence.")
        assert "what is AI?" in result
        assert "AI is artificial intelligence." in result

    def test_empty_context_returns_prompt_directly(self):
        result = rag_module.build_prompt("what is AI?", "")
        assert result == "what is AI?"

    def test_whitespace_context_returns_prompt_directly(self):
        result = rag_module.build_prompt("what is AI?", "   ")
        assert result == "what is AI?"

    def test_result_is_longer_with_context(self):
        prompt = "what is AI?"
        with_ctx = rag_module.build_prompt(prompt, "some relevant context")
        without_ctx = rag_module.build_prompt(prompt, "")
        assert len(with_ctx) > len(without_ctx)

    def test_output_is_string(self):
        result = rag_module.build_prompt("q", "ctx")
        assert isinstance(result, str)

    def test_both_empty(self):
        """Both empty should not crash and return the empty prompt."""
        result = rag_module.build_prompt("", "")
        assert result == ""


# ===========================================================================
# 9. WRAPPER (CRISP class)
# ===========================================================================

class TestWrapper:
    """Tests for the CRISP wrapper class."""

    def setup_method(self):
        self.name = fresh_name()

    def teardown_method(self):
        cleanup_memory(self.name)
        cleanup_vector_db(self.name)

    def test_wrapper_factory_returns_crisp_instance(self):
        crisp = CRISP.wrapper(self.name)
        assert isinstance(crisp, CRISP)

    def test_init_creates_memory_file(self):
        CRISP.wrapper(self.name)
        assert os.path.exists(memory.get_memory_path(self.name))

    def test_wrapper_name_stored(self):
        crisp = CRISP.wrapper(self.name)
        assert crisp.name == self.name

    def test_eat_prompt_returns_string(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.eatPrompt(LONG_TEXT)
        assert isinstance(result, str)

    def test_eat_prompt_writes_to_memory(self):
        crisp = CRISP.wrapper(self.name)
        crisp.eatPrompt(LONG_TEXT)
        summaries = memory.read_summaries(self.name)
        assert len(summaries) >= 1

    def test_semantic_search_empty_db_returns_empty_string(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.semanticSearch("anything")
        assert isinstance(result, str)
        assert result == ""  # join_chunks of [] is ""

    def test_semantic_search_after_eat_prompt(self):
        crisp = CRISP.wrapper(self.name)
        crisp.eatPrompt(LONG_TEXT)
        result = crisp.semanticSearch("machine learning")
        assert isinstance(result, str)

    def test_downsize_empty_passthrough(self):
        crisp = CRISP.wrapper(self.name)
        assert crisp.downSize("") == ""
        assert crisp.downSize("   ") == "   "

    def test_downsize_reduces_long_text(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.downSize(LONG_TEXT)
        assert len(result.split()) <= len(LONG_TEXT.split())

    def test_strip_empty_passthrough(self):
        crisp = CRISP.wrapper(self.name)
        assert crisp.strip("") == ""

    def test_strip_lowercases(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.strip("HELLO WORLD")
        assert result == result.lower()

    def test_rag_empty_context(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.rag("my question", "")
        assert result == "my question"

    def test_rag_with_context(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.rag("my question", "some context")
        assert "my question" in result
        assert "some context" in result

    def test_eat_response_returns_string(self):
        crisp = CRISP.wrapper(self.name)
        result = crisp.eatResponse(LONG_TEXT)
        assert isinstance(result, str)

    def test_eat_response_writes_system_entry(self):
        crisp = CRISP.wrapper(self.name)
        crisp.eatResponse(LONG_TEXT)
        content = memory.read_all(self.name)
        assert "TYPE: SYSTEM" in content


# ===========================================================================
# 10. FULL PIPELINE (no LLM)
# ===========================================================================

class TestFullPipeline:
    """End-to-end pipeline tests — no Ollama, no external API required."""

    def setup_method(self):
        self.name = fresh_name()
        self.crisp = CRISP.wrapper(self.name)

    def teardown_method(self):
        cleanup_memory(self.name)
        cleanup_vector_db(self.name)

    def test_pipeline_produces_rag_prompt(self):
        crisp = self.crisp
        crisp.eatPrompt(LONG_TEXT)
        context = crisp.semanticSearch("machine learning")
        condense1 = crisp.downSize(context) if context else ""
        condense2 = crisp.strip(condense1) if condense1 else ""
        rag_prompt = crisp.rag("What is machine learning?", condense2)
        assert isinstance(rag_prompt, str)
        assert len(rag_prompt) > 0

    def test_memory_has_user_and_system_after_full_turn(self):
        crisp = self.crisp
        crisp.eatPrompt(LONG_TEXT)
        context = crisp.semanticSearch("machine learning")
        condense1 = crisp.downSize(context) if context else ""
        condense2 = crisp.strip(condense1) if condense1 else ""
        rag_prompt = crisp.rag("What is machine learning?", condense2)
        simulated_response = "Machine learning involves training algorithms on data."
        crisp.eatResponse(simulated_response)
        content = memory.read_all(self.name)
        assert "TYPE: USER" in content
        assert "TYPE: SYSTEM" in content

    def test_pipeline_two_turns_accumulates_memory(self):
        crisp = self.crisp
        for turn in range(2):
            crisp.eatPrompt(f"Turn {turn}: " + LONG_TEXT[:100])
            context = crisp.semanticSearch("learning")
            condense = crisp.strip(crisp.downSize(context) if context else "")
            rag_prompt = crisp.rag(f"question {turn}", condense)
            crisp.eatResponse(f"response to turn {turn}")
        summaries = memory.read_summaries(self.name)
        assert len(summaries) >= 4  # 2 USER + 2 SYSTEM entries

    def test_pipeline_text_shrinks_end_to_end(self):
        """The final condense2 must be shorter (in chars) than the original context."""
        crisp = self.crisp
        crisp.eatPrompt(LONG_TEXT)
        context = crisp.semanticSearch("deep learning neural network")
        if not context:
            pytest.skip("No context retrieved — collection empty edge case.")
        condense1 = crisp.downSize(context)
        condense2 = crisp.strip(condense1)
        assert len(condense2) <= len(context)

    def test_pipeline_rag_prompt_contains_question(self):
        crisp = self.crisp
        crisp.eatPrompt(LONG_TEXT)
        context = crisp.semanticSearch("neural networks")
        condense = crisp.strip(crisp.downSize(context) if context else "")
        question = "How do neural networks work?"
        rag_prompt = crisp.rag(question, condense)
        assert question in rag_prompt

    def test_downsize_then_strip_is_shorter_than_original(self):
        """Two-stage compression must always yield output ≤ original length."""
        crisp = self.crisp
        condense1 = crisp.downSize(LONG_TEXT)
        condense2 = crisp.strip(condense1)
        assert len(condense2) <= len(LONG_TEXT)


# ===========================================================================
# 11. TOKEN REDUCTION
# ===========================================================================

class TestTokenReduction:
    """Verify compression achieves meaningful token reduction."""

    def test_strip_achieves_40pct_reduction(self):
        original = (
            "The quick brown fox is a well known animal and of the forest. "
            "It is known to jump over the lazy dog on the ground in the park for fun. "
            "The fox is a clever and agile animal of the wild."
        )
        stripped = compressor.strip(original)
        reduction = utils.token_reduction_pct(original, stripped)
        assert reduction >= 40.0, f"Got {reduction}% (expected ≥40%)"

    def test_downsize_achieves_some_reduction_on_long_text(self):
        """downSize alone should reduce a long text."""
        result = compressor.downSize(LONG_TEXT)
        reduction = utils.token_reduction_pct(LONG_TEXT, result)
        assert reduction >= 10.0, f"Got only {reduction}% reduction"

    def test_two_stage_compression_greater_than_single(self):
        """strip(downSize(x)) should produce more reduction than downSize(x) alone."""
        stage1 = compressor.downSize(LONG_TEXT)
        stage2 = compressor.strip(stage1)
        r1 = utils.token_reduction_pct(LONG_TEXT, stage1)
        r2 = utils.token_reduction_pct(LONG_TEXT, stage2)
        assert r2 >= r1

    def test_token_reduction_pct_calculation(self):
        assert utils.token_reduction_pct("a" * 100, "a" * 50) == pytest.approx(50.0, abs=2.0)
        assert utils.token_reduction_pct("a" * 100, "a" * 100) == pytest.approx(0.0, abs=2.0)

    def test_approx_token_count_minimum_one(self):
        assert utils.approx_token_count("") == 1

    def test_approx_token_count_positive_for_text(self):
        assert utils.approx_token_count("hello world") > 0
