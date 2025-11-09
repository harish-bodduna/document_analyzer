import re
import json
import os
import asyncio
from typing import List, Dict, Any, Optional

# candidate-date regex
DATE_CANDIDATE_RE = re.compile(
    r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s?\d{2,4}|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s*\d{4}|\d{4})\b",
    flags=re.IGNORECASE,
)


class AIParserService:
    """
    Service to parse document text (or PDF) for dates by:
      1. prefiltering candidate sentences via regex,
      2. chunking candidates to manageable size,
      3. calling OpenAI per chunk (in threads),
      4. aggregating & deduping results.
    """

    def __init__(self, model_name: str = "gpt-4o-mini", max_chars: int = 7000):
        self.model_name = model_name
        self.max_chars = max_chars

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def collect_candidate_sentences(self, full_text: str) -> List[Dict[str, Any]]:
        sentences = self.split_sentences(full_text)
        candidates = []
        for i, s in enumerate(sentences):
            if DATE_CANDIDATE_RE.search(s):
                candidates.append({"index": i, "sentence": s})
        return candidates

    def chunk_candidates_by_chars(self, candidates: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        chunks = []
        cur = []
        cur_len = 0
        for item in candidates:
            s = item["sentence"]
            l = len(s) + 1
            if cur and (cur_len + l > self.max_chars):
                chunks.append(cur)
                cur = []
                cur_len = 0
            cur.append(item)
            cur_len += l
        if cur:
            chunks.append(cur)
        return chunks
    
    def _dummy_parse_chunk(self, text_chunk: str) -> List[Dict[str, Any]]:
        """
        Deterministic local parser used when OPENAI_API_KEY is not set.
        Finds date-like substrings in each sentence and returns objects:
            { "date_text": ..., "context": ..., "page": None }
        """
        results = []
        sentences = self.split_sentences(text_chunk)
        seen = set()
        for sentence in sentences:
            found = DATE_CANDIDATE_RE.findall(sentence)
            if found:
                for date_text in found:
                    key = (date_text.strip().lower(), sentence[:200].strip().lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append(
                        {"date_text": date_text.strip(), "context": sentence.strip(), "page": None}
                    )
        return results

    def _call_model_chunk_sync(self, text_chunk: str) -> List[Dict[str, Any]]:
        """
        Synchronous model call using openai.ChatCompletion.create.
        Returns list of date objects from the model's JSON 'dates' key.
        Raises exceptions on failure.

        If OPENAI_API_KEY is set, calls OpenAI; otherwise returns dummy parse results.
        This method is synchronous and is run in a thread via asyncio.to_thread by the async wrapper.
    
        """

        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            # No key => use local fallback parser (tries llm_processor.Summarization first, then deterministic fallback)
            try:
                from app.services.local_llm_fallback import local_parse_chunk
                return local_parse_chunk(text_chunk)
            except Exception:
                # As a last-ditch fallback, fall back to old deterministic logic
                return self._dummy_parse_chunk(text_chunk)
        
        try:
            import openai
        except Exception as e:
            raise RuntimeError(f"OpenAI python client not installed: {e}")

        # openai_api_key = os.getenv("OPENAI_API_KEY")
        # if not openai_api_key:
        #     raise RuntimeError("OpenAI API key not configured (OPENAI_API_KEY)")

        openai.api_key = openai_api_key

        system_msg = "You are a Document AI assistant. Extract date occurrences from the provided text. " \
        "Return only valid JSON with key 'dates' mapping to an array of objects {date_text, context, page} (page may be null)."
        
        user_msg = (
            "Text chunk:\n\n"
            f"{text_chunk}\n\n"
            "Return only JSON, e.g. {\"dates\": [{\"date_text\":\"March 1, 2024\",\"context\":\"Deadline for Proposal\",\"page\":2}, ...]}"
        )

        resp = openai.ChatCompletion.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=1500,
        )
        assistant_text = resp["choices"][0]["message"]["content"].strip()
        
        if assistant_text.startswith("```"):
            assistant_text = assistant_text.strip("` \n")
        parsed = json.loads(assistant_text)
        return parsed.get("dates", [])

    async def _call_model_chunk(self, text_chunk: str) -> List[Dict[str, Any]]:
        """
        Run the blocking _call_model_chunk_sync in a thread to avoid blocking the event loop.
        """
        return await asyncio.to_thread(self._call_model_chunk_sync, text_chunk)

    @staticmethod
    def _normalize_key_for_dedup(item: Dict[str, Any]) -> tuple:
        return (item.get("date_text", "").lower().strip(), item.get("context", "").lower().strip()[:120])

    @staticmethod
    def _aggregate_dates_from_chunks(chunks_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        seen = set()
        aggregated = []
        for chunk_res in chunks_results:
            for it in chunk_res:
                key = AIParserService._normalize_key_for_dedup(it)
                if key in seen:
                    continue
                seen.add(key)
                aggregated.append(it)
        return aggregated

    async def parse_text(self, text: str) -> Dict[str, Any]:
        """
        Parse plain text: prefilter -> chunk -> model calls -> aggregate -> normalize field names.
        Returns { "filename": null, "dates": [ {date, context, page}, ... ] }
        """
        # 1) Prefilter candidate sentences
        candidates = self.collect_candidate_sentences(text)
        if not candidates:
            return {"filename": None, "dates": []}

        # 2) Chunk candidates
        chunks = self.chunk_candidates_by_chars(candidates)

        # 3) Launch chunk calls concurrently
        tasks = []
        for chunk in chunks:
            chunk_text = "\n".join([c["sentence"] for c in chunk])
            tasks.append(self._call_model_chunk(chunk_text))

        # gather results
        chunk_results = await asyncio.gather(*tasks, return_exceptions=True)

        # 4) convert exceptions into raised errors
        processed_results: List[List[Dict[str, Any]]] = []
        for res in chunk_results:
            if isinstance(res, Exception):
                raise res
            processed_results.append(res)

        merged = self._aggregate_dates_from_chunks(processed_results)

        # 5) Prepare short contexts for summarization (prefer sentence containing the date)
        contexts: List[str] = []
        for it in merged:
            date_text = (it.get("date_text") or it.get("date") or "").strip()
            context = it.get("context", "") or ""
            if date_text and context:
                import re as _re
                sentences = _re.split(r"(?<=[.!?])\s+", context)
                found_sentence = None
                for s in sentences:
                    if date_text.lower() in s.lower():
                        found_sentence = s.strip()
                        break
                if found_sentence:
                    context = found_sentence

            # safety trim long contexts
            MAX_CONTEXT_LEN = 400
            if len(context) > MAX_CONTEXT_LEN:
                context = context[:MAX_CONTEXT_LEN].rsplit(" ", 1)[0] + "..."
            contexts.append(context if context is not None else "")

        # 6) Attempt to summarize contexts in batch using EmbeddingModelsPipeline.summarizer
        summaries = None
        try:
            # lazy import to avoid requiring heavy deps at server start
            from app.services.models import EmbeddingModelsPipeline

            try:
                model_suite = EmbeddingModelsPipeline()
                summarizer = model_suite.summarizer
                # Batch summarize; tune lengths for concise output
                raw_summaries = summarizer(contexts, max_length=30, min_length=6, do_sample=False)
                # normalize summarizer output
                summaries = []
                for item in raw_summaries:
                    if isinstance(item, dict) and "summary_text" in item:
                        summaries.append(item["summary_text"].strip())
                    elif isinstance(item, str):
                        summaries.append(item.strip())
                    else:
                        summaries.append(str(item).strip())
            except Exception:
                # summarizer instantiation or call failed -> fall back
                summaries = None
        except Exception:
            summaries = None

        # 7) Build normalized results using summarizer output when available, otherwise short context
        import re as _re

         # helper: detect if a string is just a 4-digit year
        def _is_year_only(s: str) -> bool:
            return bool(_re.fullmatch(r"\d{4}", s.strip()))

        # helper: find a fuller date (month-name + day or numeric) inside a context string
        FULL_DATE_RE = _re.compile(
            r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s?\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s*\d{4})\b",
            flags=_re.IGNORECASE,
        )

        # helper: detect if context looks like a header (mostly uppercase or short)
        def _looks_like_header(s: str) -> bool:
            letters = [c for c in s if c.isalpha()]
            if not letters:
                return False
            upper_count = sum(1 for c in letters if c.isupper())
            ratio = upper_count / len(letters)
            # treat as header if majority letters uppercase OR the string is short (<=40) and mostly uppercase
            return ratio > 0.65 or (len(s) <= 60 and ratio > 0.5)

        normalized: List[Dict[str, Any]] = []
        for idx, it in enumerate(merged):
            date_text = (it.get("date_text") or it.get("date") or "").strip()
            context = contexts[idx] if idx < len(contexts) else (it.get("context", "") or "")
            page_val = it.get("page", None)

            # If the parser only found a year (e.g., "2022") and the context looks like a header,
            # try to find a fuller date in the context. If none found, skip this item as noise.
            if date_text and _is_year_only(date_text):
                # try to extract a fuller date from context
                fuller = FULL_DATE_RE.search(context)
                if fuller:
                    # replace date_text with fuller match
                    date_text = fuller.group(0).strip()
                else:
                    # If context looks like a header (all caps or majority uppercase), drop this item
                    if _looks_like_header(context):
                        # skip noisy year-only header entry
                        continue
                    # else keep the year-only (maybe it is meaningful) — no change

            # choose display text: summarizer output if available, else short context
            if summaries and idx < len(summaries) and summaries[idx]:
                display_text = summaries[idx]
            else:
                display_text = context

            # Compose final display as "Date: <display_text>" or just <display_text>
            if date_text:
                display = f"{date_text}: {display_text}"
            else:
                display = display_text

            # Standardize case: Title Case each word (first letter uppercase, rest lowercase)
            # Use Python .title() to achieve: "First Word Example"
            # (Note: .title() may also change acronyms; you can refine later if needed)
            display = display.title()

            # Also normalize context field to title case for consistency
            context = context.title()

            normalized.append({
                "date": date_text,
                "context": context,
                "page": page_val,
                "display": display,
            })

        return {"filename": None, "dates": normalized}

    async def parse_file(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract full text server-side (via document_ai.extract_full_text) then parse it.
        """
        try:
            from app.services.document_ai import extract_full_text
        except Exception as e:
            raise RuntimeError(f"Server-side extraction not available: {e}")

        try:
            full_text = extract_full_text(pdf_path)
        except Exception as e:
            raise RuntimeError(f"Failed extracting text from PDF: {e}")

        return await self.parse_text(full_text)

    async def parse_document(self, filename: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Orchestrator used by the router.
        If payload contains "text", parse that text; otherwise attempt server-side extraction from data/raw/{filename}.
        Returns a dict suitable for returning in the API.
        """
        payload = payload or {}
        text = payload.get("text")
        if text:
            result = await self.parse_text(text)
            result["filename"] = filename
            return result

        raw_path = f"data/raw/{filename}"
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"File not found: {raw_path}")

        result = await self.parse_file(raw_path)
        result["filename"] = filename
        return result