"""
OpenMed AI - Drug Interaction Checker Route
Combines OpenFDA data + AI for comprehensive interaction analysis
"""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from config import get_llm_service, settings
from services.openfda import get_drug_info_for_interaction
from services.prompts import DRUG_INTERACTION_PROMPT

router = APIRouter()


class DrugInteractionRequest(BaseModel):
    drugs: list[str]  # List of drug names to check
    patient_info: Optional[str] = None  # Optional: age, conditions, etc.


class DrugInteractionResponse(BaseModel):
    analysis: str
    fda_data: dict
    drugs_checked: list[str]


@router.post("/drugs/interactions", response_model=DrugInteractionResponse)
async def check_drug_interactions(request: DrugInteractionRequest):
    """
    Check interactions between multiple drugs.
    Uses OpenFDA for real data + local AI for analysis.
    """
    if not request.drugs or len(request.drugs) < 1:
        raise HTTPException(status_code=400, detail="Please provide at least one drug name.")

    if len(request.drugs) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 drugs can be checked at once.")

    # Clean drug names
    drugs = [d.strip() for d in request.drugs if d.strip()]

    try:
        # Fetch FDA data for all drugs in parallel
        fda_data = await get_drug_info_for_interaction(drugs)

        # Build FDA context summary for AI
        fda_context = "\n\n".join([
            f"Drug: {drug}\n"
            f"Warnings: {info.get('warnings', ['N/A'])[0] if info.get('found') and info.get('warnings') else 'Not found in FDA database'}\n"
            f"Known Interactions: {info.get('drug_interactions', ['N/A'])[0] if info.get('found') and info.get('drug_interactions') else 'N/A'}"
            for drug, info in fda_data.items()
        ])

        patient_context = f"\nPatient Info: {request.patient_info}" if request.patient_info else ""

        prompt = f"""{DRUG_INTERACTION_PROMPT}

--- Drugs to Analyze ---
{chr(10).join(f'- {drug}' for drug in drugs)}
{patient_context}

--- FDA Database Information ---
{fda_context}

Please provide a comprehensive interaction analysis based on this FDA data and your medical knowledge."""

        llm = get_llm_service()
        analysis = await llm.simple_generate(prompt=prompt)

        return DrugInteractionResponse(
            analysis=analysis,
            fda_data=fda_data,
            drugs_checked=drugs
        )

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Drug check failed: {str(e)}")


@router.post("/drugs/interactions/stream")
async def check_drug_interactions_stream(request: DrugInteractionRequest):
    """
    Check interactions between multiple drugs and stream response.
    """
    if not request.drugs or len(request.drugs) < 1:
        raise HTTPException(status_code=400, detail="Please provide at least one drug name.")

    if len(request.drugs) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 drugs can be checked at once.")

    drugs = [d.strip() for d in request.drugs if d.strip()]

    async def _event_stream():
        try:
            # Yield progress event for fetching FDA data (frontend can show this)
            yield f"data: {json.dumps({'status': 'fetching_fda', 'done': False})}\n\n"
            
            fda_data = await get_drug_info_for_interaction(drugs)

            fda_context = "\n\n".join([
                f"Drug: {drug}\n"
                f"Warnings: {info.get('warnings', ['N/A'])[0] if info.get('found') and info.get('warnings') else 'Not found in FDA database'}\n"
                f"Known Interactions: {info.get('drug_interactions', ['N/A'])[0] if info.get('found') and info.get('drug_interactions') else 'N/A'}"
                for drug, info in fda_data.items()
            ])

            patient_context = f"\nPatient Info: {request.patient_info}" if request.patient_info else ""

            prompt = f"""{DRUG_INTERACTION_PROMPT}

--- Drugs to Analyze ---
{chr(10).join(f'- {drug}' for drug in drugs)}
{patient_context}

--- FDA Database Information ---
{fda_context}

Please provide a comprehensive interaction analysis based on this FDA data and your medical knowledge."""

            if settings.is_ollama():
                from services.ollama_service import stream_generate
                async for token in stream_generate(prompt=prompt):
                    yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"
            else:
                llm = get_llm_service()
                response = await llm.simple_generate(prompt=prompt)
                yield f"data: {json.dumps({'token': response, 'done': False})}\n\n"

            yield f"data: {json.dumps({'token': '', 'done': True, 'fda_data': fda_data, 'drugs_checked': drugs})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

