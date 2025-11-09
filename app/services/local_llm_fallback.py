import re
from typing import List, Dict, Any

# Reuse the same candidate-date regex used elsewhere
DATE_CANDIDATE_RE = re.compile(
    r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s?\d{2,4}|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s*\d{4}|\d{4})\b",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _find_date_sentences(text: str) -> List[Dict[str, Any]]:
    """Return list of {sentence_index, sentence, found_dates}."""
    sentences = _split_sentences(text)
    results = []
    for i, s in enumerate(sentences):
        found = DATE_CANDIDATE_RE.findall(s)
        if found:
            results.append({"index": i, "sentence": s, "dates": found})
    return results


def _deterministic_local_parse(text_chunk: str) -> List[Dict[str, Any]]:
    """
    Lightweight deterministic extractor: find date-like tokens using regex
    and return objects with date_text, context (the sentence), page = None.
    """
    out = []
    seen = set()
    hits = _find_date_sentences(text_chunk)
    for hit in hits:
        sentence = hit["sentence"]
        for d in hit["dates"]:
            key = (d.strip().lower(), sentence[:200].strip().lower())
            if key in seen:
                continue
            seen.add(key)
            out.append({"date_text": d.strip(), "context": sentence.strip(), "page": None})
    return out


def _try_use_llm_processor(text_chunk: str) -> List[Dict[str, Any]]:
    """
    Try to use the project's llm_processor.Summarization to produce better summaries
    and extract normalized dates. This is optional: it will fail (and be caught)
    if the heavy dependencies (transformers, sentence-transformers, torch) are not installed.
    Returns the same list-of-dicts format as the deterministic fallback.
    """
    try:
        # Lazy import so we don't crash on module import if dependencies are missing
        from app.services.llm_processor import Summarization
    except Exception as e:
        # Not available in environment
        raise RuntimeError(f"llm_processor.Summarization not available: {e}")

    try:
        summarizer = Summarization()
        # Use summarizer.summarize_in_batches on the text chunk (it expects a list)
        # We pass the single chunk as one element; summarizer will handle batching.
        summaries = summarizer.summarize_in_batches([text_chunk], batch_size=1)
        # summaries is a list of summary strings; combine
        combined_summary = " ".join(summaries)
        # Extract date strings from the summarized text (Summarization.extract_dates exists)
        try:
            dates_found = summarizer.extract_dates(combined_summary)
        except Exception:
            # fallback to regex if extract_dates not functional
            dates_found = DATE_CANDIDATE_RE.findall(combined_summary)

        # For each date found, find a context in the original chunk (search sentences)
        sentences = _split_sentences(text_chunk)
        results = []
        seen = set()
        for df in dates_found:
            df_str = df.strip()
            # find the first sentence that contains df_str
            context = None
            for s in sentences:
                if df_str.lower() in s.lower():
                    context = s.strip()
                    break
            if context is None:
                # fallback: use the combined_summary as context
                context = combined_summary.strip()[:400]
            key = (df_str.lower(), context[:120].lower())
            if key in seen:
                continue
            seen.add(key)
            results.append({"date_text": df_str, "context": context, "page": None})
        return results
    except Exception as e:
        # If anything goes wrong using summarizer, raise to let caller fallback
        raise RuntimeError(f"llm_processor-based parse failed: {e}")


def local_parse_chunk(text_chunk: str) -> List[Dict[str, Any]]:
    """
    Public entry: attempt LLM-processor-based parsing first, fall back to deterministic local parse.
    Returns list of dicts like: {"date_text":..., "context":..., "page": None}
    """
    # First try to use the project's LLM-based summarizer (if available)
    try:
        results = _try_use_llm_processor(text_chunk)
        if results:
            return results
    except Exception:
        # ignore and use deterministic fallback
        pass

    # deterministic fallback
    return _deterministic_local_parse(text_chunk)