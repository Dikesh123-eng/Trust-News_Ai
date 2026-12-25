from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    threshold: float = Field(0.65, ge=0.5, le=0.95)


class EvidenceItem(BaseModel):
    title: str
    date: str = "n/a"
    text: str
    url: str = ""


class AnalyzeResponse(BaseModel):
    status: str  # "labeled" | "abstain"
    assessment: str
    confidence: float
    threshold: float
    evidence: list[EvidenceItem]
    disclaimer: str = "Research prototype: predictions are not verified facts."
