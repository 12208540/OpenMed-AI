"""
OpenMed AI Backend
FastAPI application entry point
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from routes import chat, prescription, reports, drugs, symptoms, settings as settings_route
from config import settings
from services.rag_service import seed_database
from services.internet import is_online, nvidia_vision_available


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: seed RAG database and log provider configuration."""
    seed_database()

    internet_ok = is_online()
    nvidia_on = nvidia_vision_available()

    print("\n  ========================================")
    print("  🌐 OpenMed AI v2.0 - Startup Checklist 🌐")
    print("  ========================================")

    # 1. Vision Provider (NVIDIA NIM)
    if nvidia_on:
        print("  Prescription / Reports  → 🌐 NVIDIA NIM (Cloud)")
    else:
        print("  Prescription / Reports  → 📴 Offline / Unavailable")
        if not settings.has_nvidia_key():
            print("  (Set NVIDIA_API_KEY in backend/.env to enable vision features)")
        elif not internet_ok:
            print("  (Cannot reach NVIDIA API. Check your internet connection.)")

    # 2. Chat / LLM Provider
    print(f"  Chat / Drugs / Symptoms → Local ({settings.OLLAMA_MODEL})")

    print("  ========================================\n")
    yield


app = FastAPI(
    title="OpenMed AI API",
    description="Open-source AI Healthcare Assistant API",
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount all routers under /api
app.include_router(chat.router,         prefix="/api", tags=["Chat"])
app.include_router(prescription.router, prefix="/api", tags=["Prescription"])
app.include_router(reports.router,      prefix="/api", tags=["Reports"])
app.include_router(drugs.router,        prefix="/api", tags=["Drugs"])
app.include_router(symptoms.router,     prefix="/api", tags=["Symptoms"])
app.include_router(settings_route.router, prefix="/api/settings", tags=["Settings"])


@app.get("/", tags=["Health"])
async def root():
    return {
        "name": "OpenMed AI",
        "version": "3.0.0",
        "status": "running",
        "chat_provider": settings.LLM_PROVIDER,
        "vision_provider": "nvidia-nim" if nvidia_vision_available() else "offline",
        "vision_model": "nvidia/llama-3.2-11b-vision-instruct" if nvidia_vision_available() else "none",
        "description": "Open-source AI Healthcare Assistant",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "service": "OpenMed AI Backend"}


@app.get("/api/llm-info", tags=["Health"])
async def llm_info():
    """Returns the currently active LLM providers and internet status."""
    online = is_online()
    nvidia_on = nvidia_vision_available()
    
    return {
        "chat_provider": settings.LLM_PROVIDER,
        "chat_model": settings.OLLAMA_MODEL if settings.is_ollama() else "unknown",
        "vision_provider": "nvidia" if nvidia_on else "offline",
        "vision_model": "nvidia/llama-3.2-11b-vision-instruct" if nvidia_on else "none",
        "nvidia_enabled": nvidia_on,
        "nvidia_key_set": settings.has_nvidia_key(),
        "internet": is_online(),
        "local": settings.is_ollama(),
        "host": settings.OLLAMA_HOST,
        "display": settings.provider_display()
    }
