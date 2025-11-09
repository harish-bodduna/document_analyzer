from pydantic import BaseModel
from typing import Dict, List, Union


class RFPAnalysisResponse(BaseModel):
    filename: str
    analysis: dict  # Change Union[str, List[str]] to Dict[str, str]
    # rag_results: dict
    # sentences: list
    # dates: str
    # filesummary: str
    # s:str
    # s1:str

# New models for Document AI endpoints
class DateContextItem(BaseModel):
    date: str
    context: str
    page: Union[int, None]

class DocumentDatesResponse(BaseModel):
    filename: str
    dates: List[DateContextItem]

