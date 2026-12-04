"""Image and audio content blocks in the form `michi prepare` reads.

- Images: raw 8-bit RGB, row by row, width and height multiples of 8
  (one token per 8x8 patch).
- Audio: 16 kHz mono, 16-bit little-endian PCM (one token per 20 ms).
"""

import base64
import io
from typing import Any, Dict, Optional

import numpy as np
import soundfile
import soxr
from PIL import Image as PILImage

Content = Dict[str, Any]


class Image:
    """Converts encoded images (JPEG, PNG, ...) to visual content blocks."""

    PATCH: int = 8
    PHOTO: int = 256
    DOCUMENT: int = 384

    @staticmethod
    def content(data: bytes, max_side: int = PHOTO) -> Optional[Content]:
        """Scale the image to fit `max_side` (keeping the aspect ratio, never
        enlarging), round both sides down to multiples of 8, and return the
        block; None for images that cannot be decoded or are too small."""
        try:
            with PILImage.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                w, h = im.size
                scale = min(1.0, max_side / max(w, h))
                nw = int(w * scale) // Image.PATCH * Image.PATCH
                nh = int(h * scale) // Image.PATCH * Image.PATCH
                if nw < 4 * Image.PATCH or nh < 4 * Image.PATCH:
                    return None
                # Resize to the scaled size, then crop the rounding remainder.
                im = im.resize((max(nw, int(w * scale)), max(nh, int(h * scale))), PILImage.BICUBIC)
                im = im.crop((0, 0, nw, nh))
                raw = im.tobytes()
        except (OSError, ValueError, PILImage.DecompressionBombError):
            return None
        return {"type": "visual", "width": nw, "height": nh, "base64": base64.b64encode(raw).decode("ascii")}

    @staticmethod
    def tokens(c: Content) -> int:
        return int(c["width"]) * int(c["height"]) // (Image.PATCH * Image.PATCH)


class Audio:
    """Converts encoded audio (FLAC, WAV, MP3, Opus, ...) to audio content blocks."""

    RATE: int = 16000
    SAMPLES_PER_TOKEN: int = 320
    MAX_SECONDS: float = 30.0
    MIN_SECONDS: float = 0.5

    @staticmethod
    def content(data: bytes, max_seconds: float = MAX_SECONDS) -> Optional[Content]:
        """Decode, mix to mono, resample to 16 kHz and return the block; None
        for audio that cannot be decoded, or is shorter than half a second
        or longer than `max_seconds` (it would not fit with its transcript)."""
        try:
            pcm, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except (RuntimeError, ValueError, soundfile.LibsndfileError):
            return None
        seconds = pcm.shape[0] / rate
        if seconds < Audio.MIN_SECONDS or seconds > max_seconds:
            return None
        mono = pcm.mean(axis=1)
        if rate != Audio.RATE:
            mono = soxr.resample(mono, rate, Audio.RATE)
        n = len(mono) // 2 * 2
        pcm16 = (np.clip(mono[:n], -1.0, 1.0) * 32767.0).astype("<i2")
        return {"type": "audio", "sample_rate": Audio.RATE, "base64": base64.b64encode(pcm16.tobytes()).decode("ascii")}

    @staticmethod
    def tokens(c: Content) -> int:
        return len(c["base64"]) * 3 // 4 // 2 // Audio.SAMPLES_PER_TOKEN
