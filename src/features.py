# Handles text segmentation (chunking) and converts text chunks into vector embeddings using pre-trained sentence-transformer models.

from __future__ import annotations

import re
from sentence_transformers import SentenceTransformer
from typing import Any
import pandas as pd
from pathlib import Path
import numpy as np

from src.data import load_eval_samples

def chunk_text(records, chunk_size=250, overlap=40):
    """
    Group paragraphs into chunks while preserving document metadata.
    Chunks do not cross source, chapter or section boundaries.
    """

    chunks = []
    grouped = {}

    for record in records:
        key = (
            record["source"],
            record["chapter"],
            record["section"]
        )
        grouped.setdefault(key, []).append(record)

    for key, paragraphs in grouped.items():
        sentences = []

        for paragraph in paragraphs:
            parts = re.split(
                r'(?<=[.!?])\s+',
                paragraph["text"]
            )
            for sentence in parts:
                if sentence.strip():
                    sentences.append({
                        "text": sentence.strip(),
                        "page": paragraph["pdf_page"]
                    })

        start = 0

        while start < len(sentences):
            end = start
            word_count = 0

            while end < len(sentences):
                sentence_words = len(
                    sentences[end]["text"].split()
                )

                if word_count + sentence_words > chunk_size and end > start:
                    break

                word_count += sentence_words
                end += 1

                if word_count >= chunk_size:
                    break

            selected = sentences[start:end]

            if not selected:
                break

            chunks.append({
                "chunk_id": len(chunks),
                "source": key[0],
                "chapter": key[1],
                "section": key[2],
                "pdf_page_start": selected[0]["page"],
                "pdf_page_end": selected[-1]["page"],
                "text": " ".join(
                    s["text"] for s in selected
                )
            })

            if end >= len(sentences):
                break

            # Keep previous sentences for context.
            next_start = end
            overlap_words = 0

            while next_start > start:
                candidate = next_start - 1
                candidate_words = len(
                    sentences[candidate]["text"].split()
                )

                if overlap_words + candidate_words > overlap:
                    break

                overlap_words += candidate_words
                next_start -= 1

            start = next_start if next_start > start else end

    return chunks


def generate_embeddings(chunks, config):
    """Generate normalized embeddings for document chunks."""

    model = SentenceTransformer(
        config["model_name"]
    )

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=config["batch_size"],
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=config["normalize_embeddings"]
    )

    return embeddings.astype("float32")

def _extract_keywords(text: str, min_len: int = 4) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9']+", (text or "").lower())
    return [t for t in tokens if len(t) >= min_len]


def is_chunk_hit(chunk: dict[str, Any], sample: dict[str, Any]) -> bool:
    """Check if the chunk contains the answer or the appropriate concept for a given sample."""
    chunk_text = (chunk.get("text") or "").lower()
    if not chunk_text:
        return False

    gold = (sample.get("gold_text") or "").lower().strip()
    if sample.get("has_gold") and gold:
        if len(gold) >= 20 and gold in chunk_text:
            return True
        if len(gold) > 50 and gold[:50] in chunk_text:
            return True

        keywords = _extract_keywords(gold)
        if keywords:
            unique_keywords = set(keywords)
            matched = sum(1 for w in unique_keywords if w in chunk_text)
            if matched / len(unique_keywords) >= 0.6:
                return True

    term = (sample.get("term") or "").lower().strip()
    if term and term in chunk_text:
        return True

    return False


def audit_chunks(chunks: list[dict[str, Any]]) -> pd.DataFrame:
    """Return a table with chunk length, page span, and metadata completeness."""
    rows = []
    for c in chunks:
        text = c.get("text") or ""
        page_start = c.get("pdf_page_start")
        page_end = c.get("pdf_page_end")
        page_span = ((int(page_end) - int(page_start) + 1) if page_start is not None and page_end is not None else None)
        rows.append(
            {
                "chunk_id": c.get("chunk_id"),
                "source": c.get("source"),
                "chapter": c.get("chapter"),
                "section": c.get("section"),
                "has_section": c.get("section") is not None,
                "page_start": page_start,
                "page_end": page_end,
                "page_span": page_span,
                "word_count": len(text.split()),
                "char_count": len(text),
            }
        )
    return pd.DataFrame(rows)


def classify_error(sample: dict[str, Any], top_chunks: list[dict[str, Any]], all_chunks: list[dict[str, Any]]) -> str:
    """Classify why a query did not achieve a hit in top_chunks."""
    if not sample.get("has_gold"):
        return "no_ground_truth_unlabeled"

    if not any(is_chunk_hit(c, sample) for c in all_chunks):
        return "not_found_in_chunks"

    if any(c.get("chapter") is None or c.get("section") is None for c in top_chunks):
        return "missing_chunk_metadata"

    exp_ch = sample.get("chapter")
    if exp_ch is not None and any(str(c.get("chapter")) == str(exp_ch) for c in top_chunks):
        return "right_chapter_wrong_chunk"

    return "wrong_chapter_or_rank"


def evaluate_retriever_on_dataset(
    eval_path: str | Path,
    chunks: list[dict[str, Any]],
    retrieve_fn: Any,
    top_k: int = 5,
    method_name: str = "retriever",
    only_with_gold: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a retriever function on evaluation samples and return summary and per-query DataFrame."""
    samples = load_eval_samples(eval_path)
    if only_with_gold:
        samples = [s for s in samples if s.get("has_gold")]

    recalls: list[float] = []
    mrrs: list[float] = []
    rows: list[dict[str, Any]] = []

    for s in samples:
        hits = retrieve_fn(s["query"], top_k=top_k) or []
        top_chunks: list[dict[str, Any]] = []
        top_scores: list[float | None] = []

        for h in hits:
            if isinstance(h, dict) and "chunk" in h:
                top_chunks.append(h["chunk"])
                top_scores.append(h.get("score"))
            elif isinstance(h, dict):
                top_chunks.append(h)
                top_scores.append(h.get("score"))

        first_rank: int | None = None
        for rank, ch in enumerate(top_chunks, start=1):
            if is_chunk_hit(ch, s):
                first_rank = rank
                break

        hit = 1.0 if first_rank is not None else 0.0
        rr = (1.0 / first_rank) if first_rank is not None else 0.0
        recalls.append(hit)
        mrrs.append(rr)

        error = "hit" if first_rank is not None else classify_error(s, top_chunks, chunks)

        rows.append(
            {
                "id": s["id"],
                "chapter": s["chapter"],
                "source_bucket": s["source_bucket"],
                "q_type": s["q_type"],
                "query": s["query"],
                "ground_truth": s["ground_truth"],
                "hit_at_k": bool(hit),
                "first_rank": first_rank,
                "rr": round(rr, 4),
                "error_type": error,
                "top1_score": round(float(top_scores[0]), 4) if top_scores and top_scores[0] is not None else None,
                "top1_chapter": top_chunks[0].get("chapter") if top_chunks else None,
                "top1_section": top_chunks[0].get("section") if top_chunks else None,
            }
        )

    df = pd.DataFrame(rows)
    
    summary = {
        "method": method_name,
        "evaluated_queries": len(df),
        f"recall@{top_k}": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        f"mrr@{top_k}": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
    }
    
    return summary, df

