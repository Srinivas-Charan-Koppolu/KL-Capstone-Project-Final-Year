"""
Speech translation engine.

English audio -> Whisper ASR -> ONE multilingual OpenRouter request
-> CONCURRENT Edge TTS (one task per language).

Design rules:
  * No global pipeline lock. Whisper access is controlled by a pool
    of model instances; everything else is safe to run concurrently.
  * No temporary files: FFmpeg writes raw PCM to a pipe, TTS audio is
    collected in memory.
  * One HTTP session per thread (requests.Session is not guaranteed
    thread-safe for concurrent use).
  * Per-language TTS failures are isolated (partial success).
"""

import asyncio
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import edge_tts
import numpy as np
import requests
from pywhispercpp.model import Model as WhisperModel


logger = logging.getLogger(__name__)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


# ============================================================
# CONFIGURATION (everything overridable through environment)
# ============================================================

class Config:
    SAMPLE_RATE = 16000
    SOURCE_LANGUAGE = "en"

    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
    # Number of independent Whisper instances. Each one can serve one
    # job at a time. More instances = more parallel ASR, more RAM/CPU.
    WHISPER_INSTANCES = int(os.getenv("WHISPER_INSTANCES", "1"))
    # 0 = library default.
    WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "0"))

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
    OPENROUTER_MODEL = os.getenv(
        "OPENROUTER_MODEL", "openai/gpt-4o-mini"
    ).strip()
    OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
    # (connect timeout, read timeout) in seconds.
    OPENROUTER_CONNECT_TIMEOUT = float(
        os.getenv("OPENROUTER_CONNECT_TIMEOUT", "3")
    )
    OPENROUTER_READ_TIMEOUT = float(
        os.getenv("OPENROUTER_READ_TIMEOUT", "15")
    )

    TTS_TIMEOUT = float(os.getenv("TTS_TIMEOUT", "10"))

    LANGUAGES = {
        "en": "English",
        "te": "Telugu",
        "hi": "Hindi",
        "ta": "Tamil",
        "kn": "Kannada",
        "ml": "Malayalam",
        "fr": "French",
        "es": "Spanish",
        "de": "German",
        "ja": "Japanese",
        "zh": "Chinese",
    }

    TTS_VOICES = {
        "en": "en-US-AriaNeural",
        "te": "te-IN-ShrutiNeural",
        "hi": "hi-IN-SwaraNeural",
        "ta": "ta-IN-PallaviNeural",
        "kn": "kn-IN-SapnaNeural",
        "ml": "ml-IN-SobhanaNeural",
        "fr": "fr-FR-DeniseNeural",
        "es": "es-ES-ElviraNeural",
        "de": "de-DE-KatjaNeural",
        "ja": "ja-JP-NanamiNeural",
        "zh": "zh-CN-XiaoxiaoNeural",
    }


# ============================================================
# DATA STRUCTURES
# ============================================================

class NoSpeechError(ValueError):
    """Audio decoded fine but contained no recognizable speech."""


@dataclass
class InputData:
    audio: bytes
    target_languages: list[str] = field(default_factory=lambda: ["te"])


@dataclass
class LanguageResult:
    language: str
    text: str
    status: str = "ok"          # "ok" | "error"
    audio: Optional[bytes] = None
    error: Optional[str] = None
    tts_ms: float = 0.0


@dataclass
class OutputData:
    transcript: str = ""
    translations: dict[str, str] = field(default_factory=dict)
    # Only languages whose TTS succeeded.
    output_audio_by_language: dict[str, bytes] = field(
        default_factory=dict
    )
    # Every requested language, including failures.
    language_results: dict[str, LanguageResult] = field(
        default_factory=dict
    )
    timings_ms: dict[str, float] = field(default_factory=dict)
    api_metrics: dict = field(default_factory=dict)
    status: str = "completed"   # "completed" | "partial"


# Callback signature: (transcript, LanguageResult) -> None
LanguageCallback = Callable[[str, LanguageResult], None]


# ============================================================
# WHISPER POOL
# ============================================================

class WhisperPool:
    """
    A fixed set of Whisper instances. A job borrows one instance,
    transcribes, and returns it. This replaces the global lock:
    instances are never shared between concurrent calls, so thread
    safety of a single instance is irrelevant.
    """

    def __init__(self, size: int):
        if size < 1:
            raise ValueError("WHISPER_INSTANCES must be >= 1.")

        self._pool: queue.Queue = queue.Queue()

        kwargs = {}
        if Config.WHISPER_THREADS > 0:
            kwargs["n_threads"] = Config.WHISPER_THREADS

        for index in range(size):
            logger.info(
                "Loading Whisper '%s' instance %d/%d",
                Config.WHISPER_MODEL,
                index + 1,
                size,
            )
            self._pool.put(WhisperModel(Config.WHISPER_MODEL, **kwargs))

    def transcribe(self, samples: np.ndarray, timings_ms: dict):
        wait_start = time.perf_counter()
        model = self._pool.get()
        timings_ms["asr_wait_ms"] = _ms(wait_start)

        try:
            run_start = time.perf_counter()
            segments = model.transcribe(
                samples,
                language=Config.SOURCE_LANGUAGE,
            )
            timings_ms["whisper_transcription_ms"] = _ms(run_start)
            return segments
        finally:
            self._pool.put(model)


# ============================================================
# PRECOMPUTATION
# ============================================================

class PreCompute:
    def __init__(self):
        self.whisper_pool: Optional[WhisperPool] = None

    def run(self):
        if not Config.OPENROUTER_API_KEY:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Put it in the "
                "environment or in a .env file."
            )

        if not Config.OPENROUTER_MODEL:
            raise RuntimeError("OPENROUTER_MODEL is not configured.")

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg was not found on PATH.")

        try:
            from importlib.metadata import version

            logger.info("edge-tts version: %s", version("edge-tts"))
        except Exception:
            logger.info("edge-tts version could not be determined.")

        self.whisper_pool = WhisperPool(Config.WHISPER_INSTANCES)

        logger.info("Pipeline resources initialized.")
        return self


# ============================================================
# PIPELINE
# ============================================================

class Model:
    def __init__(self, precompute: PreCompute):
        if precompute.whisper_pool is None:
            raise RuntimeError("PreCompute.run() must be called first.")

        self.whisper_pool = precompute.whisper_pool
        self._local = threading.local()

    # --------------------------------------------------------
    # HTTP session (one per thread)
    # --------------------------------------------------------

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)

        if session is None:
            session = requests.Session()
            session.headers.update({
                "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            })
            self._local.session = session

        return session

    # --------------------------------------------------------
    # STAGE 1: AUDIO -> ENGLISH TRANSCRIPT
    # --------------------------------------------------------

    @staticmethod
    def _decode_audio(audio: bytes) -> np.ndarray:
        """Any FFmpeg-readable audio -> mono 16 kHz float32 samples."""

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", "pipe:0",
            "-vn", "-ac", "1", "-ar", str(Config.SAMPLE_RATE),
            "-f", "s16le", "pipe:1",
        ]

        result = subprocess.run(
            command,
            input=audio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        if result.returncode != 0:
            message = result.stderr.decode("utf-8", errors="replace")
            raise ValueError(f"Audio could not be decoded: {message[:300]}")

        pcm = np.frombuffer(result.stdout, dtype=np.int16)

        if pcm.size == 0:
            raise ValueError("Decoded audio contains no samples.")

        return pcm.astype(np.float32) / 32768.0

    @staticmethod
    def _is_noise_marker(text: str) -> bool:
        """Whisper emits things like [BLANK_AUDIO] or (silence)."""

        return (
            (text.startswith("[") and text.endswith("]"))
            or (text.startswith("(") and text.endswith(")"))
        )

    def acoustic_processing(self, audio: bytes, timings_ms=None) -> str:
        if not audio:
            raise ValueError("Audio data is empty.")

        if timings_ms is None:
            timings_ms = {}

        start = time.perf_counter()
        samples = self._decode_audio(audio)
        timings_ms["audio_conversion_ms"] = _ms(start)

        segments = self.whisper_pool.transcribe(samples, timings_ms)

        parts = []
        for segment in segments:
            text = getattr(segment, "text", "").strip()
            if text and not self._is_noise_marker(text):
                parts.append(text)

        transcript = " ".join(parts).strip()

        if not transcript:
            raise NoSpeechError("No speech recognized in this chunk.")

        return transcript

    # --------------------------------------------------------
    # STAGE 2: TRANSCRIPT -> ONE MULTILINGUAL REQUEST
    # --------------------------------------------------------

    @staticmethod
    def _extract_json(content: str) -> dict:
        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.error("Invalid translation JSON: %s", content[:500])
            raise RuntimeError(
                "OpenRouter did not return valid translation JSON."
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError("Translation response must be a JSON object.")

        return data

    def translation(
        self,
        transcript: str,
        target_languages: list[str],
        timings_ms=None,
        api_metrics=None,
    ) -> dict[str, str]:
        if not transcript or not transcript.strip():
            raise ValueError("Transcript cannot be empty.")

        if not target_languages:
            raise ValueError("At least one target language is required.")

        if timings_ms is None:
            timings_ms = {}
        if api_metrics is None:
            api_metrics = {}

        requested = {
            code: Config.LANGUAGES[code] for code in target_languages
        }

        # Compact prompt: fewer prompt tokens, less time to first token.
        system_prompt = (
            "Translate the user's English text into each of these "
            f"languages (code: name): {json.dumps(requested)}. "
            "Reply with ONLY a JSON object mapping every language code "
            "to its translation string. Preserve meaning, names, numbers "
            "and a natural spoken tone. No commentary, no Markdown."
        )

        payload = {
            "model": Config.OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcript},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }

        start = time.perf_counter()
        response = self._session().post(
            Config.OPENROUTER_URL,
            json=payload,
            timeout=(
                Config.OPENROUTER_CONNECT_TIMEOUT,
                Config.OPENROUTER_READ_TIMEOUT,
            ),
        )
        timings_ms["openrouter_request_ms"] = _ms(start)

        if not response.ok:
            logger.error(
                "OpenRouter HTTP %s: %s",
                response.status_code,
                response.text[:500],
            )
            response.raise_for_status()

        body = response.json()

        api_metrics["reported_model"] = body.get("model")
        usage = body.get("usage")
        if isinstance(usage, dict):
            api_metrics["usage"] = {
                key: usage[key]
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "cost",
                )
                if key in usage
            }

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "OpenRouter returned an unexpected response."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenRouter returned empty content.")

        data = self._extract_json(content)

        translations = {}
        for code in requested:
            text = data.get(code)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(
                    f"Translation missing or invalid for '{code}'."
                )
            translations[code] = text.strip()

        return translations

    # --------------------------------------------------------
    # STAGE 3: CONCURRENT TTS
    # --------------------------------------------------------

    async def _synthesize_language(
        self,
        language: str,
        text: str,
        transcript: str,
        on_language_ready: Optional[LanguageCallback],
    ) -> LanguageResult:
        start = time.perf_counter()
        voice = Config.TTS_VOICES[language]

        async def collect() -> bytes:
            buffer = bytearray()
            communicator = edge_tts.Communicate(text=text, voice=voice)
            async for item in communicator.stream():
                if item["type"] == "audio":
                    buffer.extend(item["data"])
            return bytes(buffer)

        try:
            audio = await asyncio.wait_for(
                collect(), timeout=Config.TTS_TIMEOUT
            )

            if not audio:
                raise RuntimeError("TTS returned empty audio.")

            result = LanguageResult(
                language=language,
                text=text,
                status="ok",
                audio=audio,
                tts_ms=_ms(start),
            )
        except Exception as exc:  # isolate: one language must not sink the rest
            status_code = getattr(exc, "status", None)
            reason = (
                f"{type(exc).__name__} (HTTP {status_code})"
                if status_code
                else f"{type(exc).__name__}: {str(exc)[:120]}"
            )
            logger.warning("TTS failed for '%s': %s", language, reason)
            result = LanguageResult(
                language=language,
                text=text,
                status="error",
                error=reason,
                tts_ms=_ms(start),
            )

        # Deliver this language immediately, without waiting for others.
        if on_language_ready is not None:
            try:
                await asyncio.to_thread(
                    on_language_ready, transcript, result
                )
            except Exception:
                logger.exception(
                    "on_language_ready callback failed for '%s'", language
                )

        return result

    def speech_synthesis(
        self,
        translations: dict[str, str],
        timings_ms=None,
        on_language_ready: Optional[LanguageCallback] = None,
        transcript: str = "",
    ) -> dict[str, LanguageResult]:
        if not translations:
            raise ValueError("No translations were provided for synthesis.")

        if timings_ms is None:
            timings_ms = {}

        for code in translations:
            if code not in Config.TTS_VOICES:
                raise ValueError(f"No TTS voice configured for '{code}'.")

        async def run_all():
            return await asyncio.gather(*(
                self._synthesize_language(
                    code, text, transcript, on_language_ready
                )
                for code, text in translations.items()
            ))

        results = asyncio.run(run_all())

        for result in results:
            timings_ms[f"tts_{result.language}_ms"] = result.tts_ms

        return {result.language: result for result in results}

    # --------------------------------------------------------
    # COMPLETE PIPELINE
    # --------------------------------------------------------

    def run(
        self,
        input_data: InputData,
        on_language_ready: Optional[LanguageCallback] = None,
    ) -> OutputData:
        if not isinstance(input_data, InputData):
            raise TypeError("input_data must be an InputData instance.")

        if not input_data.audio:
            raise ValueError("Input audio cannot be empty.")

        languages: list[str] = []
        for language in input_data.target_languages or []:
            if not isinstance(language, str):
                raise ValueError("Each target language must be a string.")

            language = language.strip().lower()

            if language not in Config.LANGUAGES:
                raise ValueError(f"Unsupported target language: {language}")

            if language not in languages:
                languages.append(language)

        if not languages:
            raise ValueError("Target languages list cannot be empty.")

        timings_ms: dict = {}
        api_metrics: dict = {}
        pipeline_start = time.perf_counter()

        try:
            transcript = self.acoustic_processing(
                input_data.audio, timings_ms=timings_ms
            )

            stage = time.perf_counter()
            translations = self.translation(
                transcript, languages, timings_ms, api_metrics
            )
            timings_ms["translation_stage_total_ms"] = _ms(stage)

            stage = time.perf_counter()
            results = self.speech_synthesis(
                translations,
                timings_ms=timings_ms,
                on_language_ready=on_language_ready,
                transcript=transcript,
            )
            timings_ms["tts_stage_total_ms"] = _ms(stage)

            audio_by_language = {
                code: result.audio
                for code, result in results.items()
                if result.status == "ok"
            }

            timings_ms["pipeline_total_ms"] = _ms(pipeline_start)

            output = OutputData(
                transcript=transcript,
                translations=translations,
                output_audio_by_language=audio_by_language,
                language_results=results,
                timings_ms=dict(timings_ms),
                api_metrics=dict(api_metrics),
                status=(
                    "completed"
                    if len(audio_by_language) == len(results)
                    else "partial" if audio_by_language
                    else "tts_failed"
                ),
            )

            logger.info(
                "PIPELINE_METRICS %s",
                json.dumps(
                    {
                        "languages": languages,
                        "status": output.status,
                        "timings_ms": output.timings_ms,
                        "api_metrics": output.api_metrics,
                    },
                    ensure_ascii=False,
                ),
            )

            return output

        except NoSpeechError:
            raise
        except Exception:
            timings_ms["pipeline_total_ms"] = _ms(pipeline_start)
            logger.warning(
                "PIPELINE_FAILED %s",
                json.dumps(
                    {"languages": languages, "timings_ms": timings_ms}
                ),
            )
            raise