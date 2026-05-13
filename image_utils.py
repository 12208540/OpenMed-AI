"""
OpenMed AI - Health Chat Route
Main conversational AI health Q&A endpoint.
Strictly restricted to health, medical, nutrition, and diet topics.
Supports both standard JSON and real-time SSE streaming responses.
"""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from config import get_llm_service, settings
from services.prompts import SYSTEM_PROMPT_CHAT

router = APIRouter()

# ── Emergency keywords ────────────────────────────────────────────────────────
EMERGENCY_KEYWORDS = [
    "chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
    "heart attack", "stroke", "unconscious", "unresponsive", "severe bleeding",
    "overdose", "poisoning", "suicidal", "kill myself", "want to die",
    "choking", "anaphylaxis", "allergic reaction", "seizure", "fainted",
    "passing out", "severe pain", "can't move", "paralysis"
]

# ── Off-topic keyword sets (clearly non-health topics) ───────────────────────
OFF_TOPIC_PHRASES = [
    # Vehicles & transport
    "sports car", "best car", "car brand", "ferrari", "lamborghini", "porsche",
    "tesla model", "motorcycle", "race car", "automobile", "vehicle specs",
    # Technology (non-medical)
    "best phone", "iphone", "android", "laptop", "gaming", "video game",
    "cryptocurrency", "bitcoin", "stock market", "investment", "forex",
    # Entertainment & sports
    "football", "cricket", "basketball", "soccer", "nba", "nfl", "ipl",
    "best movie", "netflix", "music recommendation", "song lyrics",
    # Finance & law
    "loan interest", "mortgage", "tax advice", "legal advice", "lawsuit",
    # Coding & tech
    "write code", "python script", "javascript", "html tutorial",
    "explain algorithm", "machine learning model",
    # General knowledge trivia
    "capital of", "who invented", "history of", "world war", "population of",
    "weather forecast", "recipe for", "cooking tips",
]

# Health-related keywords used to exempt borderline messages
HEALTH_INDICATORS = [
    "pain", "ache", "symptom", "fever", "nausea", "vomit", "dizzy", "tired",
    "fatigue", "headache", "cough", "cold", "flu", "infection", "doctor",
    "medicine", "medication", "drug", "pill", "tablet", "dose", "dosage",
    "diet", "nutrition", "calorie", "vitamin", "supplement", "exercise",
    "weight", "blood", "heart", "lung", "kidney", "liver", "brain", "skin",
    "allergy", "diabetes", "pressure", "cancer", "anxiety", "depression",
    "sleep", "insomnia", "pregnancy", "period", "vaccine", "hospital",
    "surgery", "therapy", "mental health", "stress", "health", "medical",
    "cholesterol", "bmr", "bmi", "protein", "carb", "fat", "eating",
    "local", "privacy", "ollama", "machine", "private", "running",
]

OFF_TOPIC_RESPONSE = """🏥 **I'm a specialist health assistant** — I'm only able to help with health, medical, nutrition, and diet topics.

I can't assist with that topic. But I'm here if you have any health-related questions!

**Here's what I can help you with:**
- 🩺 **Symptoms & conditions** — understanding what might be going on
- 💊 **Medications & drug interactions** — side effects, precautions, usage
- 🥗 **Nutrition & diet advice** — meal planning, nutrition facts, weight management
- 🧠 **Mental health & wellbeing** — stress, anxiety, mood, sleep
- 🏋️ **Fitness & exercise** — workout guidance, injury prevention
- 🔬 **Medical test interpretation** — understanding your lab results

What health question can I help you with today? 😊"""


def detect_emergency(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in EMERGENCY_KEYWORDS)


def is_off_topic(text: str) -> bool:
    """
    Returns True if the message is clearly non-health related.
    First checks for explicit health indicators (exemption), then scans
    for known off-topic phrases.
    """
    lower = text.lower()

    # If the message contains health-related words, it's on-topic
    if any(indicator in lower for indicator in HEALTH_INDICATORS):
        return False

    # Check for known off-topic phrases
    return any(phrase in lower for phrase in OFF_TOPIC_PHRASES)


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[list[ChatMessage]] = []


class ChatResponse(BaseModel):
    response: str
    is_emergency: bool
    emergency_message: Optional[str] = None


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main health Q&A chat endpoint.
    Supports multi-turn conversations with history.
    Strictly restricted to health, medical, nutrition, and diet topics.
    """
    # ── Layer 1: Instant off-topic guard (no LLM call needed) ────────────────
    if is_off_topic(request.message):
        return ChatResponse(
            response=OFF_TOPIC_RESPONSE,
            is_emergency=False,
            emergency_message=None
        )

    # ── Layer 2: Emergency detection ─────────────────────────────────────────
    is_emergency = detect_emergency(request.message)

    # Build history
    history = []
    if request.history:
        for msg in request.history:
            history.append({
                "role": "model" if msg.role == "assistant" else "user",
                "content": msg.content
            })

    try:
        llm = get_llm_service()
        response = await llm.generate_chat_response(
            system_prompt=SYSTEM_PROMPT_CHAT,
            message=request.message,
            history=history[:-1] if history else []
        )

        emergency_message = None
        if is_emergency or "🚨 EMERGENCY" in response:
            is_emergency = True
            emergency_message = (
                "⚠️ EMERGENCY SITUATION DETECTED — Please call your local emergency services "
                "(911 in US, 112 in EU, 108 in India) IMMEDIATELY. Do not delay seeking emergency medical care."
            )

        return ChatResponse(
            response=response,
            is_emergency=is_emergency,
            emergency_message=emergency_message
        )

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI service error: {str(e)}")


# ── Streaming SSE endpoint ────────────────────────────────────────────────────
@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Real-time streaming chat endpoint using Server-Sent Events (SSE).
    Text tokens stream to the browser word-by-word as they are generated.
    Identical guardrails to the regular /chat endpoint.
    """
    # Layer 1: Instant off-topic guard
    if is_off_topic(request.message):
        async def _off_topic_stream():
            yield f"data: {json.dumps({'token': OFF_TOPIC_RESPONSE, 'done': False})}\n\n"
            yield f"data: {json.dumps({'token': '', 'done': True, 'is_emergency': False})}\n\n"
        return StreamingResponse(_off_topic_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # Layer 2: Emergency detection
    is_emergency = detect_emergency(request.message)
    emergency_message = None
    if is_emergency:
        emergency_message = (
            "⚠️ EMERGENCY SITUATION DETECTED — Please call your local emergency services "
            "(911 in US, 112 in EU, 108 in India) IMMEDIATELY."
        )

    # Build history
    history = []
    if request.history:
        for msg in request.history:
            history.append({
                "role": "model" if msg.role == "assistant" else "user",
                "content": msg.content
            })

    async def _event_stream():
        full_text = ""
        try:
            # The provided code edit was syntactically incorrect and would break the application.
            # To ensure the resulting file is syntactically correct and functional,
            # I am applying the intended change (removing the comment) and correcting the
            # provided `else` block to maintain functionality.
            # The `if response.status_code == 200:` line was also incorrect as `response` is not defined.

            if settings.is_ollama():
                from services.ollama_service import stream_chat_response
                async for token in stream_chat_response(
                    system_prompt=SYSTEM_PROMPT_CHAT,
                    message=request.message,
                    history=history[:-1] if history else []
                ):
                    full_text += token
                    # Check for emergency keywords appearing in the stream
                    _emergency = is_emergency or "🚨 EMERGENCY" in full_text
                    yield f"data: {json.dumps({'token': token, 'done': False, 'is_emergency': _emergency})}\n\n"
            else:
                # Gemini: non-streaming fallback
                llm = get_llm_service()
                response = await llm.generate_chat_response(
                    system_prompt=SYSTEM_PROMPT_CHAT,
                    message=request.message,
                    history=history[:-1] if history else []
                )
                full_text = response
                yield f"data: {json.dumps({'token': response, 'done': False, 'is_emergency': is_emergency})}\n\n"

            # Final done event
            final_emergency = is_emergency or "🚨 EMERGENCY" in full_text
            final_emergency_msg = emergency_message if final_emergency else None
            if final_emergency and not is_emergency:
                final_emergency_msg = (
                    "⚠️ EMERGENCY SITUATION DETECTED — Please call your local emergency services "
                    "(911 in US, 112 in EU, 108 in India) IMMEDIATELY."
                )
            yield f"data: {json.dumps({'token': '', 'done': True, 'is_emergency': final_emergency, 'emergency_message': final_emergency_msg})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
