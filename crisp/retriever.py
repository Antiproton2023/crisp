"""
retriever.py — Semantic search over memory using ChromaDB.

Responsibilities:
- Store embedded memory entries in a persistent ChromaDB collection
- Retrieve top-k relevant chunks for a given query
"""

import os
import chromadb
from chromadb.config import Settings
from crisp import embedder


def _get_collection(name: str) -> chromadb.Collection:
    """
    Get or create a ChromaDB collection for the given wrapper name.
    Persists the vector DB to data/vector_db/{name}/.
    """
    db_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "vector_db", name
    )
    os.makedirs(db_path, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def store(name: str, entry_id: str, text: str) -> None:
    """
    Embed and store a memory entry in ChromaDB.

    Args:
        name:     Wrapper name (used as collection identifier).
        entry_id: Unique ID for this entry (e.g., a timestamp string).
        text:     The text to embed and store.
    """
    collection = _get_collection(name)
    vector = embedder.embed(text)
    collection.upsert(
        ids=[entry_id],
        embeddings=[vector],
        documents=[text],
    )
    print(f"[CRISP:retriever] Stored entry '{entry_id}' in collection '{name}'")


def search(name: str, query: str, top_k: int = 3) -> list[str]:
    """
    Retrieve the top-k most semantically similar memory entries.

    Args:
        name:  Wrapper name (collection to search).
        query: The query text.
        top_k: Number of results to return.

    Returns:
        List of matching document strings, most relevant first.
    """
    collection = _get_collection(name)
    count = collection.count()
    if count == 0:
        print("[CRISP:retriever] Collection is empty — returning no results.")
        return []

    actual_k = min(top_k, count)
    query_vector = embedder.embed(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=actual_k,
    )
    docs: list[str] = results.get("documents", [[]])[0]
    print(f"[CRISP:retriever] Retrieved {len(docs)} chunks for query.")
    return docs
