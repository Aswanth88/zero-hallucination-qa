"""
retrieval.py
============
Chunking + BM25 retrieval + a Gemini-backed answer generator.

Flow:
    retrieve()            -> returns found=True only when BM25 confidence is high
    generate_with_gemini()-> called ONLY when found=True
                             Gemini must answer from the retrieved context and
                             quote the exact supporting sentence.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rank_bm25 import BM25Okapi

from ingestion import ExtractedUnit

# ---------------------------------------------------------------------------
# Tokenisation helpers (unchanged)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "as", "it", "its", "this", "that", "these", "those", "i", "you",
    "he", "she", "we", "they", "what", "which", "who", "whom", "whose",
}


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


# ---------------------------------------------------------------------------
# Chunking (unchanged)
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page: Optional[int]
    chunk_id: int


def build_chunks(
    units: List[ExtractedUnit],
    target_chars: int = 450,
    overlap_chars: int = 120,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    cid = 0
    for unit in units:
        text = unit.text or ""
        if not text.strip():
            continue
        if len(text) <= target_chars:
            chunks.append(Chunk(text=text.strip(), source=unit.source,
                                page=unit.page, chunk_id=cid))
            cid += 1
            continue
        start = 0
        while start < len(text):
            end = min(start + target_chars, len(text))
            if end < len(text):
                for sep in (". ", "! ", "? ", "\n", " "):
                    idx = text.rfind(sep, start + target_chars // 2, end)
                    if idx != -1:
                        end = idx + len(sep)
                        break
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(text=chunk_text, source=unit.source,
                                    page=unit.page, chunk_id=cid))
                cid += 1
            if end >= len(text):
                break
            start = max(end - overlap_chars, start + 1)
    return chunks


# ---------------------------------------------------------------------------
# BM25 index (unchanged)
# ---------------------------------------------------------------------------
class BM25Index:
    def __init__(self, chunks: List[Chunk]):
        if not chunks:
            raise ValueError("Cannot build a BM25 index with no chunks.")
        self.chunks = chunks
        self._tokenized = [tokenize(c.text) or ["_empty_"] for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def scores(self, query: str) -> List[float]:
        q = tokenize(query)
        if not q:
            return [0.0] * len(self.chunks)
        return [float(s) for s in self._bm25.get_scores(q)]


# ---------------------------------------------------------------------------
# Retrieval + guardrail (unchanged logic)
# ---------------------------------------------------------------------------
@dataclass
class RetrievalResult:
    found: bool
    snippet: Optional[str]
    source: Optional[str]
    page: Optional[int]
    score: float
    threshold_reason: str
    top_chunks: List[Tuple[Chunk, float]]


def retrieve(
    index: BM25Index,
    query: str,
    high_threshold: float = 1.0,
    low_threshold: float = 0.15,
    min_term_coverage: float = 0.6,
    top_k: int = 3,
) -> RetrievalResult:
    q_tokens = _content_tokens(query)
    if not q_tokens:
        return RetrievalResult(
            found=False, snippet=None, source=None, page=None,
            score=0.0,
            threshold_reason="The question has no content words to search on.",
            top_chunks=[],
        )

    scored = list(zip(index.chunks, index.scores(query)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    top_chunk, top_score = scored[0]
    top_chunks = scored[:top_k]

    if top_score >= high_threshold:
        return RetrievalResult(
            found=True,
            snippet=top_chunk.text,
            source=top_chunk.source,
            page=top_chunk.page,
            score=top_score,
            threshold_reason=f"High-confidence BM25 match (score={top_score:.2f}).",
            top_chunks=top_chunks,
        )

    if top_score >= low_threshold:
        chunk_tokens = set(_content_tokens(top_chunk.text))
        matched = sum(1 for t in q_tokens if t in chunk_tokens)
        coverage = matched / len(q_tokens) if q_tokens else 0.0
        if coverage >= min_term_coverage:
            return RetrievalResult(
                found=True,
                snippet=top_chunk.text,
                source=top_chunk.source,
                page=top_chunk.page,
                score=top_score,
                threshold_reason=(
                    f"Mid-confidence BM25 match (score={top_score:.2f}) "
                    f"with term coverage {coverage:.0%} — accepted."
                ),
                top_chunks=top_chunks,
            )
        return RetrievalResult(
            found=False, snippet=None, source=None, page=None,
            score=top_score,
            threshold_reason=(
                f"Mid-confidence BM25 score {top_score:.2f} but query-term "
                f"coverage only {coverage:.0%}. Refusing to guess."
            ),
            top_chunks=top_chunks,
        )

    return RetrievalResult(
        found=False, snippet=None, source=None, page=None,
        score=top_score,
        threshold_reason=(
            f"Best BM25 score {top_score:.2f} < minimum {low_threshold:.2f}. "
            "Not found in the provided source."
        ),
        top_chunks=top_chunks,
    )


# ---------------------------------------------------------------------------
# NEW: Gemini answer generator (only called when RetrievalResult.found is True)
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTION = """You are a strict extractive question-answering engine.
You will receive a QUESTION and one or more CONTEXT blocks retrieved from a document.

Rules:
1. Answer the question using ONLY the information in the CONTEXT.
2. If the CONTEXT does not contain the answer, reply exactly:
   "Not found in the provided source."
3. Every answer must include a short verbatim quote from the CONTEXT that supports it.
   Put the quote in quotation marks.
4. Do not add outside knowledge. Do not paraphrase beyond what the context says.
5. Keep the answer under 60 words.
"""


@dataclass
class GeminiAnswer:
    text: str
    model: str
    used_chunks: int


def generate_with_gemini(
    query: str,
    context_chunks: List[Chunk],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> GeminiAnswer:
    """Call Gemini with the retrieved chunks and the strict grounding prompt."""
    from google import genai
    from google.genai import types

    api_key = api_key or os.getenv("GEMINI_API_KEY")
    model_name = model_name or os.getenv("GEMINI_MODEL_NAME", "gemini-3-flash-preview")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment."
        )

    context_text = "\n\n".join(
        f"[Source: {c.source}"
        + (f" | page {c.page}" if c.page else "")
        + f"]\n{c.text}"
        for c in context_chunks
    )

    user_prompt = (
        f"QUESTION:\n{query}\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        "Answer using only the CONTEXT above. "
        "Quote the exact supporting sentence in quotation marks. "
        "If the answer is not present, reply 'Not found in the provided source.'"
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=512,
        ),
    )

    text = (response.text or "").strip()
    return GeminiAnswer(text=text, model=model_name, used_chunks=len(context_chunks))