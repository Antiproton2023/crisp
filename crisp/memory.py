"""
memory.py — Handles .txt-based memory storage for CRISP.

Responsibilities:
- Create data/{name}.txt if it doesn't exist
- Append timestamped USER / SYSTEM log entries
- Read raw memory text for retrieval
"""

import os
from datetime import datetime


def get_memory_path(name: str) -> str:
    """Return the absolute path for the wrapper's memory file."""
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(base_dir, exist_ok=True)
    return os.path.join(base_dir, f"{name}.txt")


def ensure_memory_file(name: str) -> str:
    """Create the memory file if it doesn't exist. Returns the file path."""
    path = get_memory_path(name)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# CRISP Memory — {name}\n")
            f.write(f"# Created: {datetime.utcnow().isoformat()}Z\n\n")
        print(f"[CRISP:memory] Created memory file: {path}")
    return path


def append_entry(name: str, entry_type: str, summary: str) -> None:
    """
    Append a log entry to the memory file.

    Format:
        [TIMESTAMP]
        TYPE: USER | SYSTEM
        SUMMARY: <text>
    """
    path = ensure_memory_file(name)
    timestamp = datetime.utcnow().isoformat() + "Z"
    block = (
        f"[{timestamp}]\n"
        f"TYPE: {entry_type.upper()}\n"
        f"SUMMARY: {summary}\n\n"
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(block)
    print(f"[CRISP:memory] Appended {entry_type} entry to {name}.txt")


def read_all(name: str) -> str:
    """Read and return the full memory file contents as a string."""
    path = ensure_memory_file(name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_summaries(name: str) -> list[str]:
    """
    Parse and return all SUMMARY lines from the memory file.
    Returns a list of summary strings (without the 'SUMMARY: ' prefix).
    """
    content = read_all(name)
    summaries = []
    for line in content.splitlines():
        if line.startswith("SUMMARY: "):
            summaries.append(line[len("SUMMARY: "):].strip())
    return summaries
