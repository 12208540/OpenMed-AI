"""
OpenMed AI — Image utility helpers
Converts AVIF/HEIC images to JPEG for compatibility with local vision models.
"""

import io
import os
import subprocess
import tempfile
from PIL import Image

# Try to register HEIF/AVIF opener
HAS_HEIF = False
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    pillow_heif.register_avif_opener()
    HAS_HEIF = True
except ImportError:
    pass


def _resize_if_needed(img: Image.Image, max_size: int = 1024) -> Image.Image:
    """Helper to scale down images that exceed the max dimension."""
    if max(img.width, img.height) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def ensure_jpeg(file_bytes: bytes, content_type: str = "") -> bytes:
    """
    Convert any image format (including AVIF/HEIC) to JPEG and aggressively scale down
    to conserve Gemini token usage (max 1024px).
    """
    # 1. Try pillow_heif first (handles AVIF/HEIC natively)
    if HAS_HEIF:
        try:
            img = Image.open(io.BytesIO(file_bytes))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = _resize_if_needed(img)
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=75)
            return out.getvalue()
        except Exception as e:
            print("pillow-heif conversion failed:", e)

    # 2. For AVIF/HEIC: use macOS sips (fallback)
    is_exotic = (
        content_type in ("image/avif", "image/heic", "image/heif")
        or "avif" in content_type
        or "heic" in content_type
        or "heif" in content_type
    )
    if is_exotic:
        tmp_in = None
        tmp_out = None
        try:
            tmp_in = tempfile.NamedTemporaryFile(suffix=".avif", delete=False)
            tmp_in.write(file_bytes)
            tmp_in.close()

            tmp_out = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            tmp_out.close()

            # Tell sips to simultaneously format and resize max edge to 1024
            result = subprocess.run(
                ["sips", "-Z", "1024", "-s", "format", "jpeg", "-s", "formatOptions", "75", tmp_in.name, "--out", tmp_out.name],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=15
            )
            if result.returncode == 0:
                with open(tmp_out.name, "rb") as f:
                    return f.read()
            else:
                print("sips conversion failed:", result.stderr.decode())
        except Exception as e:
            print("macOS sips conversion error:", e)
        finally:
            if tmp_in and os.path.exists(tmp_in.name):
                os.unlink(tmp_in.name)
            if tmp_out and os.path.exists(tmp_out.name):
                os.unlink(tmp_out.name)

    # 3. Generic PIL fallback (handles common formats: PNG, BMP, TIFF, etc.)
    try:
        img = Image.open(io.BytesIO(file_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = _resize_if_needed(img)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=75)
        return out.getvalue()
    except Exception as e:
        print(f"Final PIL fallback conversion failed: {e}")

    # If we reach here, ALL conversion attempts failed.
    raise ValueError(
        f"Unsupported image format ({content_type}). Please upload a standard JPEG or PNG."
    )
