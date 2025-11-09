import re
from typing import List, Dict

# Reasonable date pattern for many human-readable date formats (day/month/year, month names, 4-digit years)
DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s?\d{2,4}|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s*\d{4}|\d{4})\b",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    # Simple sentence splitter (keeps punctuation); good-enough for local context extraction.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def extract_dates_from_pdf(pdf_path: str, context_window: int = 1) -> List[Dict]:
    """
    Extract date strings and a local context snippet from each PDF page.
    Returns list of dicts: { "date": str, "context": str, "page": int }
    Requires PyMuPDF (pymupdf). Raises ImportError with helpful message if missing.
    """
    try:
        import fitz  # pymupdf
    except Exception as e:
        raise ImportError(
            "PyMuPDF (pymupdf) is required for PDF text extraction. Install with: pip install pymupdf"
        ) from e

    results = []
    seen = set()

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {e}") from e

    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text("text") or ""
        if not text:
            continue

        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            found = DATE_PATTERN.findall(sentence)
            if found:
                start = max(0, idx - context_window)
                end = min(len(sentences), idx + context_window + 1)
                context_snippet = " ".join(sentences[start:end])
                for date_text in found:
                    key = (date_text.strip(), page_index)
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append(
                        {
                            "date": date_text.strip(),
                            "context": context_snippet.strip(),
                            "page": page_index + 1,
                        }
                    )

    doc.close()
    return results


def extract_full_text(pdf_path: str) -> str:
    """
    Return the full textual contents of the PDF with simple page markers:
      --- PAGE N ---
    Useful when sending full text to an LLM.
    """
    try:
        import fitz  # pymupdf
    except Exception as e:
        raise ImportError(
            "PyMuPDF (pymupdf) is required for PDF text extraction. Install with: pip install pymupdf"
        ) from e

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {e}") from e

    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text") or ""
        pages.append(f"\n\n--- PAGE {page_num+1} ---\n\n{text}")

    doc.close()
    return "\n".join(pages)