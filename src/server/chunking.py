"""
Chunking (Part A improvement).

Each file is split on blank lines into topic blocks. An ALL-CAPS heading line
is carried along as the 'section' metadata of the paragraphs that follow it.
"""
import re
from pathlib import Path


def chunk_file(path: Path) -> list[tuple[str, str]]:
    """Return [(section, text), ...] for one document file."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if b.strip()]
    chunks, heading = [], None
    for block in blocks[1:]:                       # blocks[0] is the file title
        if block.isupper() and "\n" not in block:  # a section heading
            heading = block
            continue
        chunks.append((heading or "INTRO", block))
    return chunks
