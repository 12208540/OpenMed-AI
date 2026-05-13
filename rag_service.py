import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import dotenv
from config import settings

router = APIRouter()


class KeyUpdate(BaseModel):
    key: str


def _persist_key(env_var: str, value: str):
    """Helper to persist a key to the .env file and live settings."""
    env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    os.environ[env_var] = value
    if not os.path.exists(env_file):
        with open(env_file, 'w') as f:
            f.write(f"{env_var}={value}\n")
    else:
        dotenv.set_key(env_file, env_var, value)


@router.post("/nvidia-key")
async def update_nvidia_key(payload: KeyUpdate):
    """Updates the NVIDIA_API_KEY in memory and .env file."""
    new_key = payload.key.strip()
    if not new_key:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")
    settings.NVIDIA_API_KEY = new_key
    _persist_key("NVIDIA_API_KEY", new_key)
    return {"status": "success", "message": "NVIDIA NIM API key updated successfully."}

