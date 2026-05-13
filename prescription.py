"""
OpenMed AI - Symptom Checker Route
AI-powered symptom assessment with triage guidance
"""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from config import get_llm_service, settings
from services.prompts import SYMPTOM_ANALYSIS_PROMPT

router = APIRouter()


class SymptomRequest(BaseModel):
    symptoms: list[str]
    age: Optional[int] = None
    gender: Optional[str] = None
    existing_conditions: Optional[list[str]] = []
    duration: Optional[str] = None
    severity: Optional[str] = None


class SymptomResponse(BaseModel):
    analysis: str
    urgency_level: str
    is_emergency: bool


URGENCY_KEYWORDS = {
    "emergency": ["🔴", "GO TO ER", "EMERGENCY", "call 911", "emergency services"],
    "soon": ["🟠", "See Doctor Soon", "urgent care today"],
    "schedule": ["🟡", "Schedule Appointment", "within a few days"],
    "self-care": ["🟢", "Self-Care", "managed at home"]
}


def extract_urgency(analysis: str) -> tuple[str, bool]:
    """Extract urgency level from the AI response."""
    upper = analysis.upper()
    if any(kw.upper() in upper for kw in URGENCY_KEYWORDS["emergency"]):
        return "emergency", True
    elif any(kw.upper() in upper for kw in URGENCY_KEYWORDS["soon"]):
        return "soon", False
    elif any(kw.upper() in upper for kw in URGENCY_KEYWORDS["schedule"]):
        return "schedule", False
    else:
        return "self-care", False


@router.post("/symptoms", response_model=SymptomResponse)
async def check_symptoms(request: SymptomRequest):
    """
    Analyze symptoms and provide triage guidance.
    Returns possible conditions, urgency level, and home care tips.
    """
    if not request.symptoms:
        raise HTTPException(status_code=400, detail="Please provide at least one symptom.")

    # Build patient profile
    patient_profile = []
    if request.age:
        patient_profile.append(f"Age: {request.age}")
    if request.gender:
        patient_profile.append(f"Gender: {request.gender}")
    if request.existing_conditions:
        patient_profile.append(f"Existing conditions: {', '.join(request.existing_conditions)}")
    if request.duration:
        patient_profile.append(f"Duration of symptoms: {request.duration}")
    if request.severity:
        patient_profile.append(f"Severity: {request.severity}")

    prompt = f"""{SYMPTOM_ANALYSIS_PROMPT}

--- Patient Profile ---
{chr(10).join(patient_profile) if patient_profile else 'No additional patient info provided'}

--- Reported Symptoms ---
{chr(10).join(f'• {symptom}' for symptom in request.symptoms)}

Please provide a thorough symptom assessment based on the above information."""

    try:
        llm = get_llm_service()
        analysis = await llm.simple_generate(prompt=prompt)
        urgency_level, is_emergency = extract_urgency(analysis)

        return SymptomResponse(
            analysis=analysis,
            urgency_level=urgency_level,
            is_emergency=is_emergency
        )

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Symptom analysis failed: {str(e)}")


@router.post("/symptoms/stream")
async def check_symptoms_stream(request: SymptomRequest):
    """
    Analyze symptoms and stream response in real-time.
    """
    if not request.symptoms:
        raise HTTPException(status_code=400, detail="Please provide at least one symptom.")

    patient_profile = []
    if request.age:
        patient_profile.append(f"Age: {request.age}")
    if request.gender:
        patient_profile.append(f"Gender: {request.gender}")
    if request.existing_conditions:
        patient_profile.append(f"Existing conditions: {', '.join(request.existing_conditions)}")
    if request.duration:
        patient_profile.append(f"Duration of symptoms: {request.duration}")
    if request.severity:
        patient_profile.append(f"Severity: {request.severity}")

    prompt = f"""{SYMPTOM_ANALYSIS_PROMPT}

--- Patient Profile ---
{chr(10).join(patient_profile) if patient_profile else 'No additional patient info provided'}

--- Reported Symptoms ---
{chr(10).join(f'• {symptom}' for symptom in request.symptoms)}

Please provide a thorough symptom assessment based on the above information."""

    async def _event_stream():
        full_text = ""
        try:
            if settings.is_ollama():
                from services.ollama_service import stream_generate
                async for token in stream_generate(prompt=prompt):
                    full_text += token
                    urgency_level, is_emergency = extract_urgency(full_text)
                    yield f"data: {json.dumps({'token': token, 'done': False, 'urgency_level': urgency_level, 'is_emergency': is_emergency})}\n\n"
            else:
                llm = get_llm_service()
                response = await llm.simple_generate(prompt=prompt)
                full_text = response
                urgency_level, is_emergency = extract_urgency(full_text)
                yield f"data: {json.dumps({'token': response, 'done': False, 'urgency_level': urgency_level, 'is_emergency': is_emergency})}\n\n"

            final_urgency, final_emergency = extract_urgency(full_text)
            yield f"data: {json.dumps({'token': '', 'done': True, 'urgency_level': final_urgency, 'is_emergency': final_emergency})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

