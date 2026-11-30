
import subprocess

import numpy as np


def decode_audio(audio_bytes):
    """
    Convert incoming audio bytes into a Whisper-compatible waveform.

    Input:
        audio_bytes: Raw audio data (WebM, WAV, MP3, etc.)

    Output:
        NumPy float32 waveform, mono, 16 kHz.

    Raises:
        ValueError: If audio is empty or cannot be decoded.
        RuntimeError: If FFmpeg fails.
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
        "-ac", "1",
        "-ar", "16000",
        "pipe:1"
    ]

    try:
        result = subprocess.run(
            command,
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30
        )

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg audio conversion timed out.") from exc

    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and add it to PATH."
        ) from exc

    if result.returncode != 0:
        error_message = result.stderr.decode(
            "utf-8", errors="replace"
        )

        raise ValueError(
            f"Audio decoding failed: {error_message}"
        )

    if not result.stdout:
        raise ValueError("FFmpeg produced empty audio output.")

    # Convert 16-bit PCM into normalized float32 samples.
    audio = np.frombuffer(result.stdout, dtype=np.int16)

    if audio.size == 0:
        raise ValueError("Decoded audio contains no samples.")

    audio = audio.astype(np.float32) / 32768.0

    return audio
