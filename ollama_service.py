"""
OpenMed AI — Internet & Grok-4 Availability Check
Performs a fast DNS check to detect connectivity before attempting cloud API calls.
"""

import socket
import os


def is_online(host: str = "8.8.8.8", port: int = 53, timeout: float = 1.5) -> bool:
    """Return True if internet is reachable (DNS ping to Google)."""
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except OSError:
        return False


def nvidia_vision_available() -> bool:
    """
    Vision needs:
    1. NVIDIA_API_KEY is set in environment/config
    2. Active internet connection
    """
    from config import settings
    if not settings.has_nvidia_key():
        return False
    return is_online()
