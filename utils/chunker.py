import re
from typing import List, Dict
import tiktoken
from config.config import settings

enc = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, max_tokens: int | None = None, overlap: int = 60) -> List[Dict]:
    max_tokens = max_tokens or settings.MAX_CHUNK_TOKENS
    paras = re.split(r"\n\s*\n", text.strip())
    chunks = []
    buf_tokens: list[int] = []
    for p in paras:
        toks = enc.encode(p)
        if len(buf_tokens) + len(toks) > max_tokens:
            if buf_tokens:
                chunks.append({"content": enc.decode(buf_tokens)})
                buf_tokens = buf_tokens[-overlap:]
        buf_tokens += toks
    if buf_tokens:
        chunks.append({"content": enc.decode(buf_tokens)})
    return chunks
