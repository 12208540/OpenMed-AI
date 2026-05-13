"""
OpenMed AI - Medical Report Analysis Route
Vision: NVIDIA NIM when internet + NVIDIA_API_KEY available, else local Ollama (llava).
"""

import json
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import get_vision_service, settings
from services.prompts import REPORT_ANALYSIS_PROMPT
from services.rag_service import query_clinical_guidelines
from services.image_utils import ensure_jpeg

router = APIRouter()

_CLOUD_ANNOUNCE = "🌐 Using cloud AI (NVIDIA NIM)...\n\n"
_LOCAL_ANNOUNCE = "🏠 Using local AI (NVIDIA unavailable or offline)...\n\n"
_OFFLINE_WARNING = (
    "\n\n---\n⚠️ *Note: Cloud AI (NVIDIA NIM) was unavailable. "
    "This analysis was performed locally and may be less accurate.*"
)


class ReportResponse(BaseModel):
    analysis: str
    file_name: str
    ai_provider: str


async def _run_analysis(file_bytes: bytes, content_type: str):
    """
    Run report vision analysis. Returns (analysis_text, provider_name).
    Tries primary vision service first; falls back to local Ollama on any failure.
    """
    rag_context = query_clinical_guidelines(
        "general medical report abnormal lab findings reasoning", n_results=2
    )
    prompt = REPORT_ANALYSIS_PROMPT.format(rag_context=rag_context)

    vision_svc, provider_name = get_vision_service()

    try:
        if content_type == "application/pdf":
            analysis = await vision_svc.analyze_pdf(prompt=prompt, pdf_bytes=file_bytes)
        else:
            safe_bytes = ensure_jpeg(file_bytes, content_type)
            analysis = await vision_svc.analyze_image(
                prompt=prompt, image_bytes=safe_bytes, mime_type="image/jpeg"
            )
        return analysis, provider_name

    except Exception as primary_err:
        print("Vision provider '{}' failed ({}), falling back to Ollama.".format(provider_name, primary_err))
        from services import ollama_service
        try:
            if content_type == "application/pdf":
                analysis = await ollama_service.analyze_pdf(prompt=prompt, pdf_bytes=file_bytes)
            else:
                safe_bytes = ensure_jpeg(file_bytes, content_type)
                analysis = await ollama_service.analyze_image(
                    prompt=prompt, image_bytes=safe_bytes, mime_type="image/jpeg"
                )
            fallback_model = "llava [fallback]"
            return analysis + _OFFLINE_WARNING, fallback_model
        except Exception as ollama_err:
            raise HTTPException(
                status_code=503,
                detail="All AI providers failed. Primary: {}. Ollama: {}".format(primary_err, ollama_err)
            )


@router.post("/reports", response_model=ReportResponse)
async def analyze_report(file: UploadFile = File(...)):
    """
    Analyze a medical report (lab results, imaging report, pathology, etc.).
    Uses NVIDIA NIM (cloud) automatically when available, otherwise falls back to local llava.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    file_bytes = await file.read()

    if len(file_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Please upload files smaller than 20MB.")

    content_type = file.content_type or ""

    try:
        analysis, provider = await _run_analysis(file_bytes, content_type)
        return ReportResponse(
            analysis=analysis,
            file_name=file.filename,
            ai_provider=provider,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Analysis failed: " + str(e))


@router.post("/reports/stream")
async def analyze_report_stream(file: UploadFile = File(...)):
    """
    Analyze a medical report and stream the response in REAL-TIME.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    file_bytes = await file.read()

    if len(file_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Please upload files smaller than 20MB.")

    content_type = file.content_type or ""

    async def _event_stream():
        import asyncio
        from services.internet import nvidia_vision_available
        
        if not nvidia_vision_available():
            yield "data: " + json.dumps({"error": "Internet connection and NVIDIA API key are required for Report Analysis."}) + "\n\n"
            return
            
        # Immediately acknowledge connection to prevent client-side HTTP timeouts
        yield "data: " + json.dumps({"token": "🌐 Using cloud AI (NVIDIA NIM)...\n\n", "done": False}) + "\n\n"

        # Safe synchronous call: takes ~20ms, ThreadPoolExecutor caused SQLite deadlocks
        rag_context = query_clinical_guidelines(
            "general medical report abnormal lab findings reasoning", n_results=2
        )
        prompt = REPORT_ANALYSIS_PROMPT.format(rag_context=rag_context)
        vision_svc, provider_name = get_vision_service()

        try:
            # 1. Try primary provider
            if content_type == "application/pdf":
                async for token in vision_svc.stream_analyze_pdf(prompt=prompt, pdf_bytes=file_bytes):
                    yield "data: " + json.dumps({"token": token, "done": False}) + "\n\n"
            else:
                safe_bytes = ensure_jpeg(file_bytes, content_type)
                async for token in vision_svc.stream_analyze_image(prompt=prompt, image_bytes=safe_bytes, mime_type="image/jpeg"):
                    yield "data: " + json.dumps({"token": token, "done": False}) + "\n\n"
            final_provider = provider_name
        except Exception as primary_err:
            print(f"Vision provider failed: {primary_err}")
            yield "data: " + json.dumps({"error": f"AI provider failed. ({str(primary_err)})", "done": True}) + "\n\n"
            return

        done_msg = {
            "token": "",
            "done": True,
            "file_name": file.filename,
            "ai_provider": final_provider,
        }
        yield "data: " + json.dumps(done_msg) + "\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
