from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import inspect
import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logger = logging.getLogger("trustnews.backend")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _load_clip_verifier() -> Any:
    """Try importing common CLIP verification module/function names safely."""
    try:
        from backend import clip_verifier as mod  # type: ignore
        return mod
    except Exception as exc:
        logger.warning("clip_verifier import skipped: %s", exc)
        return None


def _run_clip_verification(image_bytes: bytes, claim_text: str) -> dict[str, Any]:
    mod = _load_clip_verifier()
    if mod is None:
        return {
            "available": False,
            "model": "openai/clip-vit-base-patch32",
            "verdict": "unavailable",
            "similarity": None,
            "note": "clip_verifier module not found",
        }

    fn = getattr(mod, "verify_image_claim", None) or getattr(mod, "verify_claim_image", None)
    if not callable(fn):
        return {
            "available": False,
            "model": "openai/clip-vit-base-patch32",
            "verdict": "unavailable",
            "similarity": None,
            "note": "No verify_image_claim callable in clip_verifier.py",
        }

    params = inspect.signature(fn).parameters
    try:
        if "image_bytes" in params and "claim_text" in params:
            result = fn(image_bytes=image_bytes, claim_text=claim_text)
        elif "claim" in params and "image_bytes" in params:
            result = fn(claim=claim_text, image_bytes=image_bytes)
        else:
            result = fn(image_bytes, claim_text)

        if isinstance(result, dict):
            result.setdefault("available", True)
            result.setdefault("model", "openai/clip-vit-base-patch32")
            return result

        return {
            "available": True,
            "model": "openai/clip-vit-base-patch32",
            "result": result,
        }
    except Exception as exc:
        logger.exception("CLIP verification failed")
        return {
            "available": False,
            "model": "openai/clip-vit-base-patch32",
            "verdict": "error",
            "similarity": None,
            "error": str(exc),
        }


def _retrieve_evidence(claim: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Optional RAG/evidence hook; returns [] cleanly if no retriever exists."""
    for mod_name in ("backend.rag", "backend.retriever", "backend.evidence", "backend.main"):
        try:
            mod = __import__(mod_name, fromlist=["retrieve_evidence"])
            fn = getattr(mod, "retrieve_evidence", None)
            if callable(fn) and fn is not _retrieve_evidence:
                data = fn(claim, top_k=top_k)
                if isinstance(data, list):
                    return data
        except Exception:
            continue
    return []


def _score_text_claim(claim: str, min_confidence: float, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    cleaned = claim.strip()
    has_evidence = len(evidence) > 0
    confidence = 0.78 if has_evidence else 0.52

    if confidence < min_confidence:
        assessment = "Abstain"
        decision_mode = "Threshold Guard"
    elif has_evidence:
        assessment = "Needs Verification"
        decision_mode = "RAG"
    else:
        assessment = "Unverified"
        decision_mode = "Baseline"

    return {
        "claim": cleaned,
        "assessment": assessment,
        "confidence": round(confidence, 2),
        "decision_mode": decision_mode,
        "evidence": evidence,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("TrustNews-AI backend starting up...")
    # Warm up CLIP once at startup if available
    mod = _load_clip_verifier()
    warmup = getattr(mod, "warmup", None) if mod else None
    if callable(warmup):
        try:
            warmup()
        except Exception as exc:
            logger.warning("CLIP warmup skipped: %s", exc)
    yield
    logger.info("TrustNews-AI backend shutting down...")


app = FastAPI(
    title="TrustNews-AI API",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    claim: str = Field(..., min_length=1)
    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)


@app.get("/health")
async def health() -> dict[str, Any]:
    clip_mod = _load_clip_verifier()
    return {
        "status": "ok",
        "clip_module_loaded": clip_mod is not None,
        "frontend_mounted": FRONTEND_DIR.exists(),
    }


@app.post("/analyze")
async def analyze_text(payload: AnalyzeRequest) -> dict[str, Any]:
    claim = payload.claim.strip()
    if not claim:
        raise HTTPException(status_code=400, detail="Claim cannot be empty.")

    evidence = _retrieve_evidence(claim, top_k=3)
    result = _score_text_claim(claim, payload.min_confidence, evidence)
    return result


@app.post("/analyze-image")
async def analyze_image(
    claim: str = Form(...),
    image: UploadFile = File(...),
    min_confidence: float = Form(0.65),
) -> JSONResponse:
    cleaned_claim = claim.strip()
    if not cleaned_claim:
        raise HTTPException(status_code=400, detail="Claim cannot be empty.")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    clip_result = _run_clip_verification(image_bytes=image_bytes, claim_text=cleaned_claim)
    evidence = _retrieve_evidence(cleaned_claim, top_k=3)

    similarity = clip_result.get("similarity")
    verdict = str(clip_result.get("verdict", "")).lower()

    if isinstance(similarity, (int, float)):
        if similarity >= 0.28:
            clip_verdict = "consistent"
        elif similarity >= 0.20:
            clip_verdict = "uncertain"
        else:
            clip_verdict = "mismatch"
        clip_result["verdict"] = verdict or clip_verdict
        clip_confidence = round(min(0.99, max(0.05, float(similarity) * 2.2)), 2)
    else:
        clip_confidence = 0.50

    confidence = round(max(clip_confidence, 0.72 if evidence else clip_confidence), 2)
    if confidence < min_confidence:
        assessment = "Abstain"
    elif clip_result.get("verdict") == "mismatch":
        assessment = "Image-Claim Mismatch"
    elif clip_result.get("verdict") == "consistent":
        assessment = "Visually Consistent"
    else:
        assessment = "Needs Verification"

    response_payload = {
        "claim": cleaned_claim,
        "filename": image.filename or "upload.jpg",
        "assessment": assessment,
        "confidence": confidence,
        "decision_mode": "CLIP + RAG",
        "clip": clip_result,
        "evidence": evidence,
    }
    return JSONResponse(content=response_payload)


# ALWAYS keep catch-all static mount at the very bottom so API routes are never shadowed.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
