# ─── Chat / Drug / Symptom Provider ──────────────────────────
# "ollama" = local model (default, no API key needed)
# "gemini" = Google Gemini cloud API (requires GEMINI_API_KEY)
LLM_PROVIDER=ollama

# ─── Ollama Settings (used when LLM_PROVIDER=ollama) ─────────
OLLAMA_HOST=http://localhost:11434
# Must be a vision-capable## Vision model for image/prescription/report analysis
## moondream (1.5GB) is the default as it runs efficiently on 8GB RAM machines
OLLAMA_VISION_MODEL=moondream-llama3, llava-phi3
OLLAMA_MODEL=llava

# ─── NVIDIA NIM Settings (Vision Features) ───────────────────
# Used for Prescription and Report analysis (vision features).
# When set + internet is available → NVIDIA NIM is used.
# When missing or offline → falls back to local Ollama automatically.
# Get your key at: https://build.nvidia.com
NVIDIA_API_KEY=your_nvidia_api_key_here
