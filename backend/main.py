import json
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.retriever import retriever
from backend.schemas import AnalyzeRequest, AnalyzeResponse, EvidenceItem

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "reports" / "baseline_tfidf.joblib"
CORPUS_PATH = ROOT / "data" / "evidence_corpus" / "docs.jsonl"
FRONTEND_DIR = ROOT / "frontend"
MIN_FAISS_SCORE = 0.12


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever.load()
    yield


app = FastAPI(title="TrustNews-AI API", version="0.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else None


def retrieve_evidence_keyword(query: str, top_k: int = 3) -> list[EvidenceItem]:
    if not CORPUS_PATH.exists():
        return []
    terms = {w.lower() for w in query.split() if len(w) > 3}
    scored = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            hay = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
            score = sum(1 for t in terms if t in hay)
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        EvidenceItem(
            title=d.get("title", "Source"),
            date=d.get("date", "n/a"),
            text=d.get("text", ""),
            url=d.get("url", ""),
        )
        for s, d in scored[:top_k]
        if s > 0
    ]


def retrieve_evidence(query: str, top_k: int = 3) -> list[EvidenceItem]:
    if retriever.ready:
        hits = retriever.search(query, top_k=top_k)
        return [
            EvidenceItem(
                title=d.get("title", "Source"),
                date=d.get("date", "n/a"),
                text=d.get("text", ""),
                url=d.get("url", ""),
            )
            for d in hits
            if d.get("score", 0.0) >= MIN_FAISS_SCORE
        ]
    return retrieve_evidence_keyword(query, top_k=top_k)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "retriever_ready": retriever.ready,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Baseline model not found in reports/")

    probs = model.predict_proba([req.text])[0]
    max_p = float(np.max(probs))
    pred = str(model.classes_[int(np.argmax(probs))])
    evidence = retrieve_evidence(req.text)

    if max_p < req.threshold and not evidence:
        return AnalyzeResponse(
            status="abstain",
            assessment="Insufficient evidence / Needs human review",
            confidence=round(max_p, 4),
            threshold=req.threshold,
            evidence=[],
        )

    return AnalyzeResponse(
        status="labeled",
        assessment=pred,
        confidence=round(max_p, 4),
        threshold=req.threshold,
        evidence=evidence,
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

from fastapi import File, Form, UploadFile
from backend.clip_verifier import verify_image_claim


@app.post("/analyze-image")
async def analyze_image(
    claim: str = Form(...),
    image: UploadFile = File(...),
):
    image_bytes = await image.read()
    clip_result = verify_image_claim(image_bytes=image_bytes, claim_text=claim)
    evidence = retrieve_evidence(claim, top_k=3) if "retrieve_evidence" in globals() else []
    return {
        "claim": claim,
        "filename": image.filename,
        "clip": clip_result,
        "evidence": evidence,
    }

@app.post("/analyze-image")
async def analyze_image(
    claim: str = Form(...),
    image: UploadFile = File(...),
):
    image_bytes = await image.read()
    clip_result = verify_image_claim(image_bytes=image_bytes, claim_text=claim)
    retriever_fn = globals().get("retrieve_evidence")
    evidence = retriever_fn(claim, top_k=3) if callable(retriever_fn) else []
    return {
        "claim": claim,
        "filename": image.filename,
        "clip": clip_result,
        "evidence": evidence,
    }
