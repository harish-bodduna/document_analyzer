from fastapi import APIRouter, UploadFile, File, HTTPException
import json
import os
import shutil
from app.schemas.schema import RFPAnalysisResponse
from app.services.models import EmbeddingModelsPipeline
from app.services.pdf_extractor import PDFExtractor
from app.services.llm_processor import ChunkQueryMatch, Summarization
# from app.services.semantic_chunk_processor import SemanticChunkRetriever


router = APIRouter()
emp = EmbeddingModelsPipeline()
pdf_processor = PDFExtractor()
qc_processor = ChunkQueryMatch()
ps_processor = Summarization()
# sc_processor = SemanticChunkRetriever()


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    filename = file.filename.lower()
    if not filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_path = f"data/raw/{file.filename}"
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    return {"filename": file.filename, "status": "File Uploaded Successfully"}


@router.post("/analyze/{filename}", response_model=RFPAnalysisResponse)
async def analyze_rfp(filename: str):
    # filename = filename.lower()
    raw_path = f"data/raw/{filename}"
    processed_path = f"data/processed/{filename}"
    failed_path = f"data/failed/{filename}"
    json_path = f"data/extracted_metadata/{os.path.splitext(filename)[0]}.json"

    if not os.path.exists(raw_path):
        raise HTTPException(status_code=404, detail="File not found")

    try:
        # Step 1. Read Document
        extracted_text, extracted_tables = pdf_processor.parse_text(raw_path)
        structured_content = pdf_processor.create_structured_content(extracted_text)
        # cleaned_text = pdf_processor.read_document(raw_path)
        # chunks = pdf_processor.chunk_text(cleaned_text)

        # for count, chunk in enumerate(chunks):
        #     print(f"{count}:: {len(qc_processor.model.encode(chunk))}")

        # Step 2. Dates Extraction
        # initial_results = qc_processor.get_relevant_chunks(chunks, emp.dates_first_queries)
        # filtered_chunks, _ = qc_processor.concate_and_rechunk(initial_results)
        
        # refined_results = qc_processor.refined_relevant_chunks(
        #     filtered_chunks, emp.dates_second_queries
        # )
        # refined_chunks, paragraph = qc_processor.concate_and_rechunk(refined_results)
        # combined_sentences = qc_processor.extract_sentences_with_dates(refined_chunks)
        # # # print(combined_sentences)

        # date_text_summary = ps_processor.summarize(paragraph)
        # timeline_summary = ps_processor.summarize(combined_sentences)

        # concated_summary = timeline_summary + ". " + date_text_summary
        # # summary = ps_processor.summarize(concated_summary)
        
        #########################################################################################

        # chunks_with_dates = qc_processor.find_chunks_with_dates(filtered_chunks)
        # refined_results1 = qc_processor.refined_relevant_chunks(
        #     chunks_with_dates, emp.dates_second_queries
        # )
        # refined_chunks1, paragraph1 = qc_processor.concate_and_rechunk(refined_results1)
        # combined_sentences1 = qc_processor.extract_sentences_with_dates(refined_chunks1)

        # date_text_summary1 = ps_processor.summarize(paragraph1)
        # timeline_summary1 = ps_processor.summarize(combined_sentences1)

        # concated_summary1 = timeline_summary1 + ". " + date_text_summary1
        
        ###########################################################################################

        # Step 3. Requirements Extractions
        req_initial_results = qc_processor.get_relevant_chunks(
            chunks, emp.requirement_first_queries
        )
        summarized_sentences, _ = ps_processor.get_summarized_text(req_initial_results)
        r = " ".join(summarized_sentences)

        answer = {
            "FileName": filename,
            # "Timelines": timeline_summary,
            # "Summary": concated_summary,
            "Important_Guidelines": r
        }

        output = RFPAnalysisResponse(filename=filename, analysis=answer)

        # Save to JSON
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output.dict(), f, ensure_ascii=False, indent=4)

        # Move file from raw to processed
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        shutil.move(raw_path, processed_path)

        return output

    except Exception as e:
        # If an error occurs, ensure the file is not left in the raw folder
        if os.path.exists(raw_path):
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            shutil.move(raw_path, failed_path)
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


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
