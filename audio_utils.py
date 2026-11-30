
import subprocess

import numpy as np


# Audio configuration
SAMPLE_RATE = 16_000
CHANNELS = 1
PCM_DTYPE = np.int16
PCM_NORMALIZATION_FACTOR = 32_768.0
FFMPEG_TIMEOUT = 30


def decode_audio(audio_bytes: bytes) -> np.ndarray:
    """
    Decode audio bytes into a Whisper-compatible waveform.

    Supports audio formats recognized by FFmpeg (WebM, WAV, MP3, etc.).

    Args:
        audio_bytes: Raw encoded audio bytes.

    Returns:
        A mono, 16 kHz, normalized float32 NumPy waveform.

    Raises:
        ValueError: If the input is empty or audio decoding fails.
        RuntimeError: If FFmpeg is unavailable or conversion fails.
    """
    if not audio_bytes:
        raise ValueError("Received empty audio data.")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE),
        "pipe:1",
    ]

    try:
        result = subprocess.run(
            command,
            input=audio_bytes,
            capture_output=True,
            check=False,
            timeout=FFMPEG_TIMEOUT,
        )

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "FFmpeg audio conversion timed out."
        ) from exc

    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and add it to PATH."
        ) from exc

    if result.returncode != 0:
        error_message = result.stderr.decode(
            "utf-8",
            errors="replace",
        ).strip()

        raise RuntimeError(
            f"FFmpeg audio conversion failed: {error_message}"
        )

    if not result.stdout:
        raise ValueError("FFmpeg produced empty audio output.")

    # Convert raw PCM bytes into normalized float32 samples.
    audio = np.frombuffer(
        result.stdout,
        dtype=PCM_DTYPE,
    )

    if audio.size == 0:
        raise ValueError("Decoded audio contains no samples.")

    return audio.astype(np.float32) / PCM_NORMALIZATION_FACTOR
