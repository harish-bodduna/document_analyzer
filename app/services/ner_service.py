import os
import json
import asyncio
from typing import List, Dict, Any, Optional

# Paragraph splitter: split on two or more newlines
def split_into_paragraphs(text: str) -> List[str]:
    paras = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    return paras

class NERService:
    """
    Uses OpenAI ChatCompletion to extract Persons, Places, Dates and a 1-line summary
    for each paragraph.
    """

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        # Optionally tune concurrency
        self.max_concurrent_calls = 8

    def _build_prompt_for_paragraph(self, paragraph: str) -> str:
        return (
            "You are a precise Document Assistant. Given the paragraph below, "
            "extract three things:\n\n"
            "1) persons — a JSON array of person names mentioned (or empty array)\n"
            "2) places — a JSON array of place names (cities, organizations with locations, countries, etc.)\n"
            "3) dates — a JSON array of date mentions as they appear in the text (keep original text, e.g., 'March 1, 2024' or '03/01/2024').\n"
            "4) summary — a one-sentence plain English summary of the paragraph of what this paragraph is taking about, who it is talking about and what is the purpose of the paragraph.(concisely describe the action or intent).\n\n"
            "Return ONLY valid JSON in this exact format:\n"
            '{"persons": [...], "places": [...], "dates": [...], "summary": "..." }\n\n'
            "Paragraph:\n\n"
            f"{paragraph}\n\n"
            "Return strictly JSON with the fields persons, places, dates, summary. Do not output any prose or markdown fences."
        )

    def _parse_assistant_json(self, assistant_text: str) -> Dict[str, Any]:
        # Defensive cleanup: remove code fences or stray text before JSON
        txt = assistant_text.strip()
        if txt.startswith("```"):
            # strip first/last code fences
            txt = txt.strip("` \n")
        # model might return small extra text; try to find the first { ... } block
        first_brace = txt.find("{")
        last_brace = txt.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            txt = txt[first_brace:last_brace+1]
        # Parse
        return json.loads(txt)

    def _call_openai_sync(self, paragraph: str) -> Dict[str, Any]:
        """
        Synchronous call to OpenAI. Will be run in a thread by the async wrapper.
        Raises RuntimeError on missing API key or openai package.
        """
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set; NERService requires OpenAI credentials")

        try:
            import openai
        except Exception as e:
            raise RuntimeError(f"OpenAI python client not installed: {e}")

        openai.api_key = openai_api_key

        prompt = self._build_prompt_for_paragraph(paragraph)
        # Use ChatCompletion create (legacy) for consistency with other code
        resp = openai.ChatCompletion.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a helpful Document Assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=800,
        )

        assistant_text = resp["choices"][0]["message"]["content"]
        parsed = self._parse_assistant_json(assistant_text)
        # Ensure lists and summary exist
        return {
            "persons": parsed.get("persons", []),
            "places": parsed.get("places", []),
            "dates": parsed.get("dates", []),
            "summary": parsed.get("summary", "") if parsed.get("summary") else "",
        }

    async def _call_openai_async(self, paragraph: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._call_openai_sync, paragraph)

    async def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Analyze the full text by paragraph. Returns:
        { "paragraphs": [ { "index": i, "paragraph": "...", "persons": [...], "places": [...], "dates": [...], "summary": "..." }, ... ] }
        """
        paras = split_into_paragraphs(text)
        if not paras:
            return {"paragraphs": []}

        # Limit concurrency with semaphore
        semaphore = asyncio.Semaphore(self.max_concurrent_calls)

        async def _safe_call(i: int, para: str):
            async with semaphore:
                try:
                    result = await self._call_openai_async(para)
                    result_obj = {
                        "index": i,
                        "paragraph": para,
                        "persons": result.get("persons", []),
                        "places": result.get("places", []),
                        "dates": result.get("dates", []),
                        "summary": result.get("summary", ""),
                    }
                except Exception as e:
                    # return error indicator for item so caller can see which paragraphs failed
                    result_obj = {
                        "index": i,
                        "paragraph": para,
                        "error": str(e),
                        "persons": [],
                        "places": [],
                        "dates": [],
                        "summary": "",
                    }
                return result_obj

        tasks = [_safe_call(i, p) for i, p in enumerate(paras)]
        results = await asyncio.gather(*tasks)
        return {"paragraphs": results}

    async def analyze_file(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract full text server-side (via document_ai.extract_full_text) and analyze it.
        """
        try:
            from app.services.document_ai import extract_full_text
        except Exception as e:
            raise RuntimeError(f"Server-side extraction not available: {e}")

        text = extract_full_text(pdf_path)
        return await self.analyze_text(text)