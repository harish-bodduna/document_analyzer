from fastapi import APIRouter, UploadFile, File, HTTPException, Body
from typing import List, Dict, Any
import json
import os, re
import shutil
from app.schemas.schema import RFPAnalysisResponse, DocumentDatesResponse

router = APIRouter()

# Lazy-initialized singletons for heavy processors (avoid import-time model loading)
_emp = None
_pdf_processor = None
_qc_processor = None
_ps_processor = None


def init_processors():
    """
    Initialize heavy processors on demand. Import modules here so that
    starting uvicorn / importing the router won't require the ML/pdf libs.
    """
    global _emp, _pdf_processor, _qc_processor, _ps_processor

    if _emp is None:
        try:
            from app.services.models import EmbeddingModelsPipeline
        except Exception as e:
            raise RuntimeError(f"Failed to import EmbeddingModelsPipeline: {e}")
        _emp = EmbeddingModelsPipeline()

    if _pdf_processor is None:
        try:
            from app.services.pdf_extractor import PDFExtractor
        except Exception as e:
            raise RuntimeError(f"Failed to import PDFExtractor: {e}")
        _pdf_processor = PDFExtractor()

    if _qc_processor is None or _ps_processor is None:
        try:
            from app.services.llm_processor import ChunkQueryMatch, Summarization
        except Exception as e:
            raise RuntimeError(f"Failed to import LLM processors: {e}")
        _qc_processor = ChunkQueryMatch()
        _ps_processor = Summarization()


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    filename = file.filename
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_path = f"data/raw/{filename}"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    return {"filename": filename, "status": "File Uploaded Successfully"}


@router.post("/analyze/{filename}", response_model=RFPAnalysisResponse)
async def analyze_rfp(filename: str):
    # Initialize heavy processors lazily
    try:
        init_processors()
    except RuntimeError as e:
        # Return a 500 describing why init failed (useful for dev)
        raise HTTPException(status_code=500, detail=str(e))

    raw_path = f"data/raw/{filename}"
    processed_path = f"data/processed/{filename}"
    failed_path = f"data/failed/{filename}"
    json_path = f"data/extracted_metadata/{os.path.splitext(filename)[0]}.json"

    if not os.path.exists(raw_path):
        raise HTTPException(status_code=404, detail="File not found")

    try:
        # Step 1. Read Document
        extracted_text, extracted_tables = _pdf_processor.parse_text(raw_path)
        structured_content = _pdf_processor.create_structured_content(extracted_text)

        # Minimal stubbed result so analyze returns successfully in dev mode.
        answer = {
            "FileName": filename,
            "Summary": "Parsing succeeded. Analysis pipeline not executed in lightweight dev mode.",
            "StructuredContentPreview": {
                k: (v[:200] + "..." if len(v) > 200 else v)
                for k, v in (structured_content or {}).items()
            },
        }
        output = RFPAnalysisResponse(filename=filename, analysis=answer)

        # Save a minimal JSON output
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output.dict(), f, ensure_ascii=False, indent=4)

        # Move file to processed for status tracking
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        shutil.move(raw_path, processed_path)

        return output

    except Exception as e:
        # If an error occurs, ensure the file is not left in the raw folder
        if os.path.exists(raw_path):
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            shutil.move(raw_path, failed_path)
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


@router.get("/extract_dates/{filename}", response_model=DocumentDatesResponse)
async def extract_dates_endpoint(filename: str):
    """
    Extract dates + short context from an uploaded PDF using server-side PyMuPDF (pymupdf).
    Returns DocumentDatesResponse.
    """
    raw_path = f"data/raw/{filename}"
    if not os.path.exists(raw_path):
        raise HTTPException(status_code=404, detail="File not found")

    try:
        # import here so the router import doesn't require pymupdf at startup
        from app.services.document_ai import extract_dates_from_pdf
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document extraction helper cannot be imported (is pymupdf installed?): {e}",
        )

    try:
        items = extract_dates_from_pdf(raw_path, context_window=1)
        dates = [{"date": it["date"], "context": it["context"], "page": it["page"]} for it in items]
        return DocumentDatesResponse(filename=filename, dates=dates)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Date extraction failed: {e}")

@router.post("/ai_parse/{filename}")
async def ai_parse_document(filename: str, payload: dict = Body(...)):
    """
    Delegates AI parsing orchestration to AIParserService.
    Accepts payload = {"text": "<extracted text>"} (preferred) or payload = {} to perform server-side extraction.
    """
    try:
        from app.services.ai_parser_service import AIParserService
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI parser service not available: {e}")

    service = AIParserService()
    try:
        result = await service.parse_document(filename, payload)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{filename}")
async def get_file_status(filename: str):
    raw_path = f"data/raw/{filename}"
    processed_path = f"data/processed/{filename}"
    json_path = f"data/extracted_metadata/{os.path.splitext(filename)[0]}.json"

    if os.path.exists(processed_path):
        return {"status": "processed", "filename": filename}
    elif os.path.exists(raw_path):
        return {"status": "uploaded", "filename": filename}
    elif os.path.exists(json_path):
        return {"status": "analyzed", "filename": filename}
    else:
        raise HTTPException(status_code=404, detail="File not found")

