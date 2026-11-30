
"""
Speech translation engine.

English audio -> Whisper ASR -> ONE multilingual OpenRouter request
-> CONCURRENT Edge TTS (one task per language).

Design rules:
  * No global pipeline lock. Whisper access is controlled by a pool
    of model instances; everything else is safe to run concurrently.
  * No temporary files: FFmpeg writes raw PCM to a pipe, TTS audio is
    collected in memory.
  * One HTTP session per thread.
  * Per-language TTS failures are isolated (partial success).
  * All performance traces use the centralized tracer.py module.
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
import uuid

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

# Centralized timestamped JSON logger.
from tracer import trace


logger = logging.getLogger(__name__)


# ============================================================
# TRACE HELPERS
# ============================================================

def _ms(start: float) -> float:
    return round(
        (time.perf_counter() - start) * 1000,
        3,
    )


def trace_start(
    pipeline_id: str,
    stage: str,
    **details,
) -> float:
    """Record the beginning of a processing stage."""

    start = time.perf_counter()

    trace(
        "stage_started",
        pipeline_id=pipeline_id,
        stage=stage,
        **details,
    )

    return start


def trace_end(
    pipeline_id: str,
    stage: str,
    start: float,
    **details,
):
    """Record successful stage completion and duration."""

    trace(
        "stage_completed",
        pipeline_id=pipeline_id,
        stage=stage,
        duration_ms=_ms(start),
        status="success",
        **details,
    )


def trace_failed(
    pipeline_id: str,
    stage: str,
    start: Optional[float] = None,
    error: Optional[Exception] = None,
    **details,
):
    """Record stage failure, duration, and exception details."""

    record = {
        "pipeline_id": pipeline_id,
        "stage": stage,
        "status": "error",
        **details,
    }

    if start is not None:
        record["duration_ms"] = _ms(start)

    if error is not None:
        record["error_type"] = type(error).__name__
        record["error"] = str(error)[:300]

    trace(
        "stage_failed",
        **record,
    )


# ============================================================
# CONFIGURATION
# ============================================================

class Config:

    SAMPLE_RATE = 16000
    SOURCE_LANGUAGE = "en"

    WHISPER_MODEL = os.getenv(
        "WHISPER_MODEL",
        "base",
    )

    WHISPER_INSTANCES = int(
        os.getenv("WHISPER_INSTANCES", "1")
    )

    WHISPER_THREADS = int(
        os.getenv("WHISPER_THREADS", "0")
    )

    OPENROUTER_API_KEY = os.getenv(
        "OPENROUTER_API_KEY",
        "",
    ).strip()

    OPENROUTER_MODEL = os.getenv(
        "OPENROUTER_MODEL",
        "openai/gpt-4o-mini",
    ).strip()

    OPENROUTER_URL = (
        "https://openrouter.ai/api/v1/chat/completions"
    )

    OPENROUTER_CONNECT_TIMEOUT = float(
        os.getenv("OPENROUTER_CONNECT_TIMEOUT", "3")
    )

    OPENROUTER_READ_TIMEOUT = float(
        os.getenv("OPENROUTER_READ_TIMEOUT", "15")
    )

    TTS_TIMEOUT = float(
        os.getenv("TTS_TIMEOUT", "10")
    )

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
    """Audio decoded successfully but contained no recognizable speech."""


@dataclass
class InputData:

    audio: bytes

    target_languages: list[str] = field(
        default_factory=lambda: ["te"]
    )


@dataclass
class LanguageResult:

    language: str
    text: str

    status: str = "ok"

    audio: Optional[bytes] = None
    error: Optional[str] = None

    tts_ms: float = 0.0


@dataclass
class OutputData:

    transcript: str = ""

    translations: dict[str, str] = field(
        default_factory=dict
    )

    output_audio_by_language: dict[str, bytes] = field(
        default_factory=dict
    )

    language_results: dict[str, LanguageResult] = field(
        default_factory=dict
    )

    timings_ms: dict[str, float] = field(
        default_factory=dict
    )

    api_metrics: dict = field(
        default_factory=dict
    )

    status: str = "completed"


LanguageCallback = Callable[
    [str, LanguageResult],
    None,
]


# ============================================================
# WHISPER POOL
# ============================================================

class WhisperPool:
    """
    Fixed pool of independent Whisper instances.

    A transcription job borrows one model and returns it
    after processing. A model is never shared by two jobs.
    """

    def __init__(self, size: int):

        if size < 1:
            raise ValueError(
                "WHISPER_INSTANCES must be >= 1."
            )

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

            self._pool.put(
                WhisperModel(
                    Config.WHISPER_MODEL,
                    **kwargs,
                )
            )

    def transcribe(
        self,
        samples: np.ndarray,
        timings_ms: dict,
        pipeline_id: str,
    ):

        # ----------------------------------------------------
        # Wait for available model
        # ----------------------------------------------------

        wait_start = trace_start(
            pipeline_id,
            "whisper_pool",
            action="waiting_for_model",
        )

        model = self._pool.get()

        timings_ms["asr_wait_ms"] = _ms(wait_start)

        trace_end(
            pipeline_id,
            "whisper_pool",
            wait_start,
            model_acquired=True,
        )

        try:

            # ------------------------------------------------
            # Whisper transcription
            # ------------------------------------------------

            transcription_start = trace_start(
                pipeline_id,
                "whisper",
                action="transcription",
                sample_count=int(samples.size),
                sample_rate=Config.SAMPLE_RATE,
                audio_duration_seconds=round(
                    samples.size / Config.SAMPLE_RATE,
                    3,
                ),
            )

            try:

                segments = model.transcribe(
                    samples,
                    language=Config.SOURCE_LANGUAGE,
                )

                timings_ms[
                    "whisper_transcription_ms"
                ] = _ms(transcription_start)

                trace_end(
                    pipeline_id,
                    "whisper",
                    transcription_start,
                    segment_count=len(segments),
                )

                return segments

            except Exception as exc:

                timings_ms[
                    "whisper_transcription_ms"
                ] = _ms(transcription_start)

                trace_failed(
                    pipeline_id,
                    "whisper",
                    transcription_start,
                    error=exc,
                )

                raise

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
                "OPENROUTER_API_KEY is not set. "
                "Put it in the environment or in a .env file."
            )

        if not Config.OPENROUTER_MODEL:

            raise RuntimeError(
                "OPENROUTER_MODEL is not configured."
            )

        if shutil.which("ffmpeg") is None:

            raise RuntimeError(
                "FFmpeg was not found on PATH."
            )

        try:

            from importlib.metadata import version

            logger.info(
                "edge-tts version: %s",
                version("edge-tts"),
            )

        except Exception:

            logger.info(
                "edge-tts version could not be determined."
            )

        self.whisper_pool = WhisperPool(
            Config.WHISPER_INSTANCES
        )

        logger.info(
            "Pipeline resources initialized."
        )

        return self


# ============================================================
# PIPELINE MODEL
# ============================================================

class Model:

    def __init__(self, precompute: PreCompute):

        if precompute.whisper_pool is None:

            raise RuntimeError(
                "PreCompute.run() must be called first."
            )

        self.whisper_pool = precompute.whisper_pool

        self._local = threading.local()

    # ========================================================
    # HTTP SESSION: ONE SESSION PER THREAD
    # ========================================================

    def _session(self) -> requests.Session:

        session = getattr(
            self._local,
            "session",
            None,
        )

        if session is None:

            session = requests.Session()

            session.headers.update({
                "Authorization": (
                    f"Bearer {Config.OPENROUTER_API_KEY}"
                ),
                "Content-Type": "application/json",
            })

            self._local.session = session

        return session

    # ========================================================
    # STAGE 1: AUDIO DECODING
    # ========================================================

    @staticmethod
    def _decode_audio(audio: bytes) -> np.ndarray:

        """Any FFmpeg-readable audio -> mono 16 kHz float32."""

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-i", "pipe:0",
            "-vn",
            "-ac", "1",
            "-ar", str(Config.SAMPLE_RATE),
            "-f", "s16le",
            "pipe:1",
        ]

        result = subprocess.run(
            command,
            input=audio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        if result.returncode != 0:

            message = result.stderr.decode(
                "utf-8",
                errors="replace",
            )

            raise ValueError(
                f"Audio could not be decoded: {message[:300]}"
            )

        pcm = np.frombuffer(
            result.stdout,
            dtype=np.int16,
        )

        if pcm.size == 0:

            raise ValueError(
                "Decoded audio contains no samples."
            )

        return pcm.astype(np.float32) / 32768.0

    @staticmethod
    def _is_noise_marker(text: str) -> bool:

        return (
            (text.startswith("[") and text.endswith("]"))
            or
            (text.startswith("(") and text.endswith(")"))
        )

    # ========================================================
    # STAGE 1: AUDIO -> ENGLISH TRANSCRIPT
    # ========================================================

    def acoustic_processing(
        self,
        audio: bytes,
        timings_ms=None,
        pipeline_id: str = "standalone",
    ) -> str:

        if not audio:

            raise ValueError(
                "Audio data is empty."
            )

        if timings_ms is None:
            timings_ms = {}

        trace(
            "audio_received",
            pipeline_id=pipeline_id,
            stage="audio_input",
            audio_size_bytes=len(audio),
        )

        # ----------------------------------------------------
        # FFmpeg conversion
        # ----------------------------------------------------

        conversion_start = trace_start(
            pipeline_id,
            "ffmpeg",
            action="audio_conversion",
            input_size_bytes=len(audio),
            output_sample_rate=Config.SAMPLE_RATE,
            output_channels=1,
        )

        try:

            samples = self._decode_audio(audio)

            timings_ms["audio_conversion_ms"] = _ms(
                conversion_start
            )

            trace_end(
                pipeline_id,
                "ffmpeg",
                conversion_start,
                sample_count=int(samples.size),
                duration_seconds=round(
                    samples.size / Config.SAMPLE_RATE,
                    3,
                ),
                output_sample_rate=Config.SAMPLE_RATE,
            )

        except Exception as exc:

            timings_ms["audio_conversion_ms"] = _ms(
                conversion_start
            )

            trace_failed(
                pipeline_id,
                "ffmpeg",
                conversion_start,
                error=exc,
            )

            raise

        # ----------------------------------------------------
        # Whisper transcription
        # ----------------------------------------------------

        segments = self.whisper_pool.transcribe(
            samples,
            timings_ms,
            pipeline_id,
        )

        parts = []

        for segment in segments:

            text = getattr(
                segment,
                "text",
                "",
            ).strip()

            if text and not self._is_noise_marker(text):

                parts.append(text)

        transcript = " ".join(parts).strip()

        if not transcript:

            trace(
                "no_speech_detected",
                pipeline_id=pipeline_id,
                stage="transcription",
                segment_count=len(segments),
            )

            raise NoSpeechError(
                "No speech recognized in this chunk."
            )

        trace(
            "transcript_ready",
            pipeline_id=pipeline_id,
            stage="transcription",
            segment_count=len(segments),
            transcript_characters=len(transcript),
        )

        return transcript

    # ========================================================
    # STAGE 2: JSON EXTRACTION
    # ========================================================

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

            logger.error(
                "Invalid translation JSON: %s",
                content[:500],
            )

            raise RuntimeError(
                "OpenRouter did not return valid translation JSON."
            ) from exc

        if not isinstance(data, dict):

            raise RuntimeError(
                "Translation response must be a JSON object."
            )

        return data

    # ========================================================
    # STAGE 2: TRANSCRIPT -> MULTILINGUAL TRANSLATION
    # ========================================================

    def translation(
        self,
        transcript: str,
        target_languages: list[str],
        timings_ms=None,
        api_metrics=None,
        pipeline_id: str = "standalone",
    ) -> dict[str, str]:

        if not transcript or not transcript.strip():

            raise ValueError(
                "Transcript cannot be empty."
            )

        if not target_languages:

            raise ValueError(
                "At least one target language is required."
            )

        if timings_ms is None:
            timings_ms = {}

        if api_metrics is None:
            api_metrics = {}

        requested = {
            code: Config.LANGUAGES[code]
            for code in target_languages
        }

        # ----------------------------------------------------
        # Build multilingual prompt
        # ----------------------------------------------------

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
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": transcript,
                },
            ],

            "temperature": 0,

            "response_format": {
                "type": "json_object",
            },
        }

        # ----------------------------------------------------
        # OpenRouter request
        # ----------------------------------------------------

        request_start = trace_start(
            pipeline_id,
            "openrouter",
            action="translation_request",
            model=Config.OPENROUTER_MODEL,
            target_languages=target_languages,
            language_count=len(target_languages),
        )

        try:

            response = self._session().post(
                Config.OPENROUTER_URL,
                json=payload,
                timeout=(
                    Config.OPENROUTER_CONNECT_TIMEOUT,
                    Config.OPENROUTER_READ_TIMEOUT,
                ),
            )

            timings_ms["openrouter_request_ms"] = _ms(
                request_start
            )

            trace_end(
                pipeline_id,
                "openrouter",
                request_start,
                http_status=response.status_code,
                response_ok=response.ok,
            )

        except Exception as exc:

            timings_ms["openrouter_request_ms"] = _ms(
                request_start
            )

            trace_failed(
                pipeline_id,
                "openrouter",
                request_start,
                error=exc,
                model=Config.OPENROUTER_MODEL,
            )

            raise

        if not response.ok:

            logger.error(
                "OpenRouter HTTP %s: %s",
                response.status_code,
                response.text[:500],
            )

            response.raise_for_status()

        # ----------------------------------------------------
        # Extract API response
        # ----------------------------------------------------

        try:

            body = response.json()

            api_metrics["reported_model"] = body.get(
                "model"
            )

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

            content = body[
                "choices"
            ][0][
                "message"
            ][
                "content"
            ]

        except (KeyError, IndexError, TypeError, ValueError) as exc:

            trace_failed(
                pipeline_id,
                "openrouter_response",
                error=exc,
            )

            raise RuntimeError(
                "OpenRouter returned an unexpected response."
            ) from exc

        if not isinstance(content, str) or not content.strip():

            raise RuntimeError(
                "OpenRouter returned empty content."
            )

        data = self._extract_json(content)

        # ----------------------------------------------------
        # Validate all requested translations
        # ----------------------------------------------------

        translations = {}

        for code in requested:

            text = data.get(code)

            if not isinstance(text, str) or not text.strip():

                raise RuntimeError(
                    f"Translation missing or invalid for '{code}'."
                )

            translations[code] = text.strip()

        trace(
            "translations_ready",
            pipeline_id=pipeline_id,
            stage="translation",
            languages=list(translations.keys()),
            translation_count=len(translations),
            translated_characters={
                code: len(text)
                for code, text in translations.items()
            },
        )

        return translations

    # ========================================================
    # STAGE 3: CONCURRENT EDGE TTS
    # ========================================================

    async def _synthesize_language(
        self,
        language: str,
        text: str,
        transcript: str,
        on_language_ready: Optional[LanguageCallback],
        pipeline_id: str,
    ) -> LanguageResult:

        voice = Config.TTS_VOICES[language]

        # ----------------------------------------------------
        # Start individual language synthesis
        # ----------------------------------------------------

        start = trace_start(
            pipeline_id,
            "tts",
            action="synthesis",
            language=language,
            voice=voice,
            text_characters=len(text),
        )

        async def collect() -> bytes:

            buffer = bytearray()

            communicator = edge_tts.Communicate(
                text=text,
                voice=voice,
            )

            async for item in communicator.stream():

                if item["type"] == "audio":

                    buffer.extend(item["data"])

            return bytes(buffer)

        # ----------------------------------------------------
        # Generate audio
        # ----------------------------------------------------

        try:

            audio = await asyncio.wait_for(
                collect(),
                timeout=Config.TTS_TIMEOUT,
            )

            if not audio:

                raise RuntimeError(
                    "TTS returned empty audio."
                )

            result = LanguageResult(
                language=language,
                text=text,
                status="ok",
                audio=audio,
                tts_ms=_ms(start),
            )

            trace_end(
                pipeline_id,
                "tts",
                start,
                language=language,
                voice=voice,
                audio_size_bytes=len(audio),
                text_characters=len(text),
            )

        except Exception as exc:

            status_code = getattr(
                exc,
                "status",
                None,
            )

            reason = (
                f"{type(exc).__name__} (HTTP {status_code})"
                if status_code
                else (
                    f"{type(exc).__name__}: "
                    f"{str(exc)[:120]}"
                )
            )

            logger.warning(
                "TTS failed for '%s': %s",
                language,
                reason,
            )

            result = LanguageResult(
                language=language,
                text=text,
                status="error",
                error=reason,
                tts_ms=_ms(start),
            )

            trace_failed(
                pipeline_id,
                "tts",
                start,
                error=exc,
                language=language,
                voice=voice,
            )

        # ----------------------------------------------------
        # Deliver language result immediately
        # ----------------------------------------------------

        if on_language_ready is not None:

            callback_start = trace_start(
                pipeline_id,
                "callback",
                action="language_result_delivery",
                language=language,
                tts_status=result.status,
            )

            try:

                await asyncio.to_thread(
                    on_language_ready,
                    transcript,
                    result,
                )

                trace_end(
                    pipeline_id,
                    "callback",
                    callback_start,
                    language=language,
                    delivered=True,
                )

            except Exception as exc:

                logger.exception(
                    "on_language_ready callback failed for '%s'",
                    language,
                )

                trace_failed(
                    pipeline_id,
                    "callback",
                    callback_start,
                    error=exc,
                    language=language,
                    delivered=False,
                )

        return result

    # ========================================================
    # CONCURRENT TTS EXECUTION
    # ========================================================

    def speech_synthesis(
        self,
        translations: dict[str, str],
        timings_ms=None,
        on_language_ready: Optional[LanguageCallback] = None,
        transcript: str = "",
        pipeline_id: str = "standalone",
    ) -> dict[str, LanguageResult]:

        if not translations:

            raise ValueError(
                "No translations were provided for synthesis."
            )

        if timings_ms is None:
            timings_ms = {}

        for code in translations:

            if code not in Config.TTS_VOICES:

                raise ValueError(
                    f"No TTS voice configured for '{code}'."
                )

        # ----------------------------------------------------
        # Create and execute concurrent tasks
        # ----------------------------------------------------

        async def run_all():

            trace(
                "concurrent_tasks_started",
                pipeline_id=pipeline_id,
                stage="tts_stage",
                languages=list(translations.keys()),
                task_count=len(translations),
            )

            return await asyncio.gather(*(
                self._synthesize_language(
                    code,
                    text,
                    transcript,
                    on_language_ready,
                    pipeline_id,
                )
                for code, text in translations.items()
            ))

        tts_start = trace_start(
            pipeline_id,
            "tts_stage",
            action="concurrent_synthesis",
            languages=list(translations.keys()),
            language_count=len(translations),
        )

        try:

            results = asyncio.run(run_all())

            for result in results:

                timings_ms[
                    f"tts_{result.language}_ms"
                ] = result.tts_ms

            successful_languages = [
                result.language
                for result in results
                if result.status == "ok"
            ]

            failed_languages = [
                result.language
                for result in results
                if result.status == "error"
            ]

            trace_end(
                pipeline_id,
                "tts_stage",
                tts_start,
                successful_languages=successful_languages,
                failed_languages=failed_languages,
                successful_count=len(successful_languages),
                failed_count=len(failed_languages),
                task_count=len(results),
            )

            return {
                result.language: result
                for result in results
            }

        except Exception as exc:

            trace_failed(
                pipeline_id,
                "tts_stage",
                tts_start,
                error=exc,
            )

            raise

    # ========================================================
    # COMPLETE PIPELINE
    # ========================================================

    def run(
        self,
        input_data: InputData,
        on_language_ready: Optional[LanguageCallback] = None,
    ) -> OutputData:

        # ----------------------------------------------------
        # Input validation
        # ----------------------------------------------------

        if not isinstance(input_data, InputData):

            raise TypeError(
                "input_data must be an InputData instance."
            )

        if not input_data.audio:

            raise ValueError(
                "Input audio cannot be empty."
            )

        languages: list[str] = []

        for language in input_data.target_languages or []:

            if not isinstance(language, str):

                raise ValueError(
                    "Each target language must be a string."
                )

            language = language.strip().lower()

            if language not in Config.LANGUAGES:

                raise ValueError(
                    f"Unsupported target language: {language}"
                )

            if language not in languages:

                languages.append(language)

        if not languages:

            raise ValueError(
                "Target languages list cannot be empty."
            )

        # ----------------------------------------------------
        # Create unique execution ID
        # ----------------------------------------------------

        pipeline_id = uuid.uuid4().hex[:12]

        timings_ms: dict = {}
        api_metrics: dict = {}

        pipeline_start = time.perf_counter()

        trace(
            "pipeline_started",
            pipeline_id=pipeline_id,
            stage="pipeline",
            audio_size_bytes=len(input_data.audio),
            target_languages=languages,
            language_count=len(languages),
        )

        try:

            # ================================================
            # STAGE 1: AUDIO -> TRANSCRIPT
            # ================================================

            transcript = self.acoustic_processing(
                input_data.audio,
                timings_ms=timings_ms,
                pipeline_id=pipeline_id,
            )

            # ================================================
            # STAGE 2: TRANSCRIPT -> TRANSLATIONS
            # ================================================

            translation_start = trace_start(
                pipeline_id,
                "translation_stage",
                target_languages=languages,
            )

            translations = self.translation(
                transcript,
                languages,
                timings_ms,
                api_metrics,
                pipeline_id=pipeline_id,
            )

            timings_ms[
                "translation_stage_total_ms"
            ] = _ms(translation_start)

            trace_end(
                pipeline_id,
                "translation_stage",
                translation_start,
                translation_count=len(translations),
                languages=list(translations.keys()),
            )

            # ================================================
            # STAGE 3: CONCURRENT TTS
            # ================================================

            tts_stage_start = time.perf_counter()

            results = self.speech_synthesis(
                translations,
                timings_ms=timings_ms,
                on_language_ready=on_language_ready,
                transcript=transcript,
                pipeline_id=pipeline_id,
            )

            timings_ms[
                "tts_stage_total_ms"
            ] = _ms(tts_stage_start)

            # ================================================
            # COLLECT SUCCESSFUL AUDIO
            # ================================================

            audio_by_language = {

                code: result.audio

                for code, result in results.items()

                if result.status == "ok"

            }

            # ================================================
            # FINAL PIPELINE METRICS
            # ================================================

            timings_ms[
                "pipeline_total_ms"
            ] = _ms(pipeline_start)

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

            # ------------------------------------------------
            # Final success event
            # ------------------------------------------------

            trace(
                "pipeline_completed",
                pipeline_id=pipeline_id,
                stage="pipeline",
                status=output.status,
                requested_languages=languages,
                successful_languages=list(
                    audio_by_language.keys()
                ),
                failed_languages=[
                    code
                    for code, result in results.items()
                    if result.status == "error"
                ],
                timings_ms=output.timings_ms,
                api_metrics=output.api_metrics,
            )

            logger.info(
                "PIPELINE_METRICS %s",
                json.dumps(
                    {
                        "pipeline_id": pipeline_id,
                        "languages": languages,
                        "status": output.status,
                        "timings_ms": output.timings_ms,
                        "api_metrics": output.api_metrics,
                    },
                    ensure_ascii=False,
                ),
            )

            return output

        # ----------------------------------------------------
        # No speech handling
        # ----------------------------------------------------

        except NoSpeechError as exc:

            timings_ms[
                "pipeline_total_ms"
            ] = _ms(pipeline_start)

            trace_failed(
                pipeline_id,
                "pipeline",
                pipeline_start,
                error=exc,
                final_status="no_speech",
                languages=languages,
                timings_ms=timings_ms,
            )

            raise

        # ----------------------------------------------------
        # General pipeline failure
        # ----------------------------------------------------

        except Exception as exc:

            timings_ms[
                "pipeline_total_ms"
            ] = _ms(pipeline_start)

            trace_failed(
                pipeline_id,
                "pipeline",
                pipeline_start,
                error=exc,
                languages=languages,
                timings_ms=timings_ms,
            )

            logger.warning(
                "PIPELINE_FAILED %s",
                json.dumps(
                    {
                        "pipeline_id": pipeline_id,
                        "languages": languages,
                        "timings_ms": timings_ms,
                        "error": str(exc)[:300],
                    },
                    ensure_ascii=False,
                ),
            )

            raise


# """
# Speech translation engine.

# English audio -> Whisper ASR -> ONE multilingual OpenRouter request
# -> CONCURRENT Edge TTS (one task per language).

# Design rules:
#   * No global pipeline lock. Whisper access is controlled by a pool
#     of model instances; everything else is safe to run concurrently.
#   * No temporary files: FFmpeg writes raw PCM to a pipe, TTS audio is
#     collected in memory.
#   * One HTTP session per thread (requests.Session is not guaranteed
#     thread-safe for concurrent use).
#   * Per-language TTS failures are isolated (partial success).
#   * Timestamped JSON tracing is written to test_results.txt.
# """

# import asyncio
# import contextvars
# import json
# import logging
# import os
# import queue
# import shutil
# import subprocess
# import threading
# import time
# import uuid

# from datetime import datetime
# from dataclasses import dataclass, field
# from typing import Callable, Optional

# try:
#     from dotenv import load_dotenv
#     load_dotenv()
# except ImportError:
#     pass

# import edge_tts
# import numpy as np
# import requests

# from pywhispercpp.model import Model as WhisperModel


# logger = logging.getLogger(__name__)


# # ============================================================
# # TIMESTAMPED PIPELINE TRACE LOGGER
# # ============================================================

# TRACE_LOGGER = logging.getLogger("pipeline_trace")
# TRACE_LOGGER.setLevel(logging.INFO)
# TRACE_LOGGER.propagate = False

# # Append all trace records to test_results.txt.
# # The logging handler serializes writes from concurrent threads
# # within this process.

# if not any(
#     getattr(handler, "_pipeline_trace_handler", False)
#     for handler in TRACE_LOGGER.handlers
# ):
#     trace_handler = logging.FileHandler(
#         "test_results.txt",
#         mode="a",
#         encoding="utf-8",
#     )

#     trace_handler.setFormatter(
#         logging.Formatter("%(message)s")
#     )

#     trace_handler._pipeline_trace_handler = True
#     TRACE_LOGGER.addHandler(trace_handler)


# # Every pipeline execution receives its own ID.
# # ContextVar keeps IDs isolated across threads and async tasks.

# _pipeline_trace_id = contextvars.ContextVar(
#     "pipeline_trace_id",
#     default=None,
# )


# def trace_event(stage: str, event: str, **details):
#     """
#     Write one timestamped JSON event to test_results.txt.

#     Every event contains:
#       - Timestamp with milliseconds and timezone.
#       - Pipeline execution ID.
#       - Stage.
#       - Event name.
#       - Additional event-specific details.
#     """

#     record = {
#         "timestamp": datetime.now().astimezone().isoformat(
#             timespec="milliseconds"
#         ),
#         "pipeline_id": _pipeline_trace_id.get(),
#         "stage": stage,
#         "event": event,
#         **details,
#     }

#     TRACE_LOGGER.info(
#         json.dumps(
#             record,
#             ensure_ascii=False,
#             default=str,
#         )
#     )


# def trace_start(stage: str, **details) -> float:
#     """Record a stage start and return its performance timer."""

#     start = time.perf_counter()

#     trace_event(
#         stage,
#         "started",
#         **details,
#     )

#     return start


# def trace_end(
#     stage: str,
#     start: float,
#     status: str = "success",
#     **details,
# ):
#     """Record a successful or completed stage with duration."""

#     trace_event(
#         stage,
#         "completed",
#         duration_ms=round(
#             (time.perf_counter() - start) * 1000,
#             3,
#         ),
#         status=status,
#         **details,
#     )


# def trace_failed(
#     stage: str,
#     start: Optional[float] = None,
#     error: Optional[Exception] = None,
#     **details,
# ):
#     """Record a failed stage with its duration and error details."""

#     record = {
#         "status": "error",
#         **details,
#     }

#     if start is not None:
#         record["duration_ms"] = round(
#             (time.perf_counter() - start) * 1000,
#             3,
#         )

#     if error is not None:
#         record["error_type"] = type(error).__name__
#         record["error"] = str(error)[:300]

#     trace_event(
#         stage,
#         "failed",
#         **record,
#     )


# def _ms(start: float) -> float:
#     return round(
#         (time.perf_counter() - start) * 1000,
#         3,
#     )


# # ============================================================
# # CONFIGURATION
# # ============================================================

# class Config:

#     SAMPLE_RATE = 16000
#     SOURCE_LANGUAGE = "en"

#     WHISPER_MODEL = os.getenv(
#         "WHISPER_MODEL",
#         "base",
#     )

#     WHISPER_INSTANCES = int(
#         os.getenv("WHISPER_INSTANCES", "1")
#     )

#     WHISPER_THREADS = int(
#         os.getenv("WHISPER_THREADS", "0")
#     )

#     OPENROUTER_API_KEY = os.getenv(
#         "OPENROUTER_API_KEY",
#         "",
#     ).strip()

#     OPENROUTER_MODEL = os.getenv(
#         "OPENROUTER_MODEL",
#         "openai/gpt-4o-mini",
#     ).strip()

#     OPENROUTER_URL = (
#         "https://openrouter.ai/api/v1/chat/completions"
#     )

#     OPENROUTER_CONNECT_TIMEOUT = float(
#         os.getenv("OPENROUTER_CONNECT_TIMEOUT", "3")
#     )

#     OPENROUTER_READ_TIMEOUT = float(
#         os.getenv("OPENROUTER_READ_TIMEOUT", "15")
#     )

#     TTS_TIMEOUT = float(
#         os.getenv("TTS_TIMEOUT", "10")
#     )

#     LANGUAGES = {
#         "en": "English",
#         "te": "Telugu",
#         "hi": "Hindi",
#         "ta": "Tamil",
#         "kn": "Kannada",
#         "ml": "Malayalam",
#         "fr": "French",
#         "es": "Spanish",
#         "de": "German",
#         "ja": "Japanese",
#         "zh": "Chinese",
#     }

#     TTS_VOICES = {
#         "en": "en-US-AriaNeural",
#         "te": "te-IN-ShrutiNeural",
#         "hi": "hi-IN-SwaraNeural",
#         "ta": "ta-IN-PallaviNeural",
#         "kn": "kn-IN-SapnaNeural",
#         "ml": "ml-IN-SobhanaNeural",
#         "fr": "fr-FR-DeniseNeural",
#         "es": "es-ES-ElviraNeural",
#         "de": "de-DE-KatjaNeural",
#         "ja": "ja-JP-NanamiNeural",
#         "zh": "zh-CN-XiaoxiaoNeural",
#     }


# # ============================================================
# # DATA STRUCTURES
# # ============================================================

# class NoSpeechError(ValueError):
#     """Audio decoded fine but contained no recognizable speech."""


# @dataclass
# class InputData:

#     audio: bytes

#     target_languages: list[str] = field(
#         default_factory=lambda: ["te"]
#     )


# @dataclass
# class LanguageResult:

#     language: str
#     text: str

#     status: str = "ok"

#     audio: Optional[bytes] = None
#     error: Optional[str] = None

#     tts_ms: float = 0.0


# @dataclass
# class OutputData:

#     transcript: str = ""

#     translations: dict[str, str] = field(
#         default_factory=dict
#     )

#     output_audio_by_language: dict[str, bytes] = field(
#         default_factory=dict
#     )

#     language_results: dict[str, LanguageResult] = field(
#         default_factory=dict
#     )

#     timings_ms: dict[str, float] = field(
#         default_factory=dict
#     )

#     api_metrics: dict = field(
#         default_factory=dict
#     )

#     status: str = "completed"


# # Callback signature:
# # (transcript, LanguageResult) -> None

# LanguageCallback = Callable[
#     [str, LanguageResult],
#     None,
# ]


# # ============================================================
# # WHISPER POOL
# # ============================================================

# class WhisperPool:
#     """
#     A fixed set of Whisper instances.

#     A job borrows one instance, transcribes, and returns it.

#     Instances are never shared between concurrent transcription
#     calls.
#     """

#     def __init__(self, size: int):

#         if size < 1:
#             raise ValueError(
#                 "WHISPER_INSTANCES must be >= 1."
#             )

#         self._pool: queue.Queue = queue.Queue()

#         kwargs = {}

#         if Config.WHISPER_THREADS > 0:
#             kwargs["n_threads"] = Config.WHISPER_THREADS

#         for index in range(size):

#             logger.info(
#                 "Loading Whisper '%s' instance %d/%d",
#                 Config.WHISPER_MODEL,
#                 index + 1,
#                 size,
#             )

#             self._pool.put(
#                 WhisperModel(
#                     Config.WHISPER_MODEL,
#                     **kwargs,
#                 )
#             )

#     def transcribe(
#         self,
#         samples: np.ndarray,
#         timings_ms: dict,
#     ):

#         # ----------------------------------------------------
#         # Wait for an available Whisper instance
#         # ----------------------------------------------------

#         wait_start = trace_start(
#             "whisper_pool",
#             action="waiting_for_model",
#         )

#         model = self._pool.get()

#         timings_ms["asr_wait_ms"] = _ms(wait_start)

#         trace_end(
#             "whisper_pool",
#             wait_start,
#             model_acquired=True,
#         )

#         try:

#             # ------------------------------------------------
#             # Whisper transcription
#             # ------------------------------------------------

#             run_start = trace_start(
#                 "whisper",
#                 action="transcription",
#                 sample_count=int(samples.size),
#                 sample_rate=Config.SAMPLE_RATE,
#                 audio_duration_seconds=round(
#                     samples.size / Config.SAMPLE_RATE,
#                     3,
#                 ),
#             )

#             try:

#                 segments = model.transcribe(
#                     samples,
#                     language=Config.SOURCE_LANGUAGE,
#                 )

#                 timings_ms[
#                     "whisper_transcription_ms"
#                 ] = _ms(run_start)

#                 trace_end(
#                     "whisper",
#                     run_start,
#                     segment_count=len(segments),
#                 )

#                 return segments

#             except Exception as exc:

#                 timings_ms[
#                     "whisper_transcription_ms"
#                 ] = _ms(run_start)

#                 trace_failed(
#                     "whisper",
#                     run_start,
#                     error=exc,
#                 )

#                 raise

#         finally:

#             # Always return the model to the pool.
#             self._pool.put(model)


# # ============================================================
# # PRECOMPUTATION
# # ============================================================

# class PreCompute:

#     def __init__(self):

#         self.whisper_pool: Optional[WhisperPool] = None

#     def run(self):

#         if not Config.OPENROUTER_API_KEY:

#             raise RuntimeError(
#                 "OPENROUTER_API_KEY is not set. "
#                 "Put it in the environment or in a .env file."
#             )

#         if not Config.OPENROUTER_MODEL:

#             raise RuntimeError(
#                 "OPENROUTER_MODEL is not configured."
#             )

#         if shutil.which("ffmpeg") is None:

#             raise RuntimeError(
#                 "FFmpeg was not found on PATH."
#             )

#         try:

#             from importlib.metadata import version

#             logger.info(
#                 "edge-tts version: %s",
#                 version("edge-tts"),
#             )

#         except Exception:

#             logger.info(
#                 "edge-tts version could not be determined."
#             )

#         self.whisper_pool = WhisperPool(
#             Config.WHISPER_INSTANCES
#         )

#         logger.info(
#             "Pipeline resources initialized."
#         )

#         return self


# # ============================================================
# # PIPELINE
# # ============================================================

# class Model:

#     def __init__(self, precompute: PreCompute):

#         if precompute.whisper_pool is None:

#             raise RuntimeError(
#                 "PreCompute.run() must be called first."
#             )

#         self.whisper_pool = precompute.whisper_pool

#         self._local = threading.local()

#     # ========================================================
#     # HTTP SESSION: ONE SESSION PER THREAD
#     # ========================================================

#     def _session(self) -> requests.Session:

#         session = getattr(
#             self._local,
#             "session",
#             None,
#         )

#         if session is None:

#             session = requests.Session()

#             session.headers.update({
#                 "Authorization": (
#                     f"Bearer {Config.OPENROUTER_API_KEY}"
#                 ),
#                 "Content-Type": "application/json",
#             })

#             self._local.session = session

#         return session

#     # ========================================================
#     # STAGE 1: AUDIO DECODING
#     # ========================================================

#     @staticmethod
#     def _decode_audio(audio: bytes) -> np.ndarray:

#         """
#         Any FFmpeg-readable audio ->
#         mono 16 kHz float32 samples.
#         """

#         command = [
#             "ffmpeg",
#             "-hide_banner",
#             "-loglevel", "error",
#             "-nostdin",
#             "-i", "pipe:0",
#             "-vn",
#             "-ac", "1",
#             "-ar", str(Config.SAMPLE_RATE),
#             "-f", "s16le",
#             "pipe:1",
#         ]

#         result = subprocess.run(
#             command,
#             input=audio,
#             stdout=subprocess.PIPE,
#             stderr=subprocess.PIPE,
#             check=False,
#         )

#         if result.returncode != 0:

#             message = result.stderr.decode(
#                 "utf-8",
#                 errors="replace",
#             )

#             raise ValueError(
#                 f"Audio could not be decoded: {message[:300]}"
#             )

#         pcm = np.frombuffer(
#             result.stdout,
#             dtype=np.int16,
#         )

#         if pcm.size == 0:

#             raise ValueError(
#                 "Decoded audio contains no samples."
#             )

#         return pcm.astype(np.float32) / 32768.0

#     @staticmethod
#     def _is_noise_marker(text: str) -> bool:

#         """
#         Whisper emits things like:
#         [BLANK_AUDIO] or (silence).
#         """

#         return (
#             (text.startswith("[") and text.endswith("]"))
#             or
#             (text.startswith("(") and text.endswith(")"))
#         )

#     # ========================================================
#     # STAGE 1: AUDIO -> ENGLISH TRANSCRIPT
#     # ========================================================

#     def acoustic_processing(
#         self,
#         audio: bytes,
#         timings_ms=None,
#     ) -> str:

#         if not audio:

#             raise ValueError(
#                 "Audio data is empty."
#             )

#         if timings_ms is None:
#             timings_ms = {}

#         trace_event(
#             "audio_input",
#             "received",
#             audio_size_bytes=len(audio),
#         )

#         # ----------------------------------------------------
#         # FFmpeg conversion
#         # ----------------------------------------------------

#         conversion_start = trace_start(
#             "ffmpeg",
#             action="audio_conversion",
#             input_size_bytes=len(audio),
#             output_sample_rate=Config.SAMPLE_RATE,
#             output_channels=1,
#         )

#         try:

#             samples = self._decode_audio(audio)

#             timings_ms["audio_conversion_ms"] = _ms(
#                 conversion_start
#             )

#             trace_end(
#                 "ffmpeg",
#                 conversion_start,
#                 sample_count=int(samples.size),
#                 duration_seconds=round(
#                     samples.size / Config.SAMPLE_RATE,
#                     3,
#                 ),
#                 output_sample_rate=Config.SAMPLE_RATE,
#             )

#         except Exception as exc:

#             timings_ms["audio_conversion_ms"] = _ms(
#                 conversion_start
#             )

#             trace_failed(
#                 "ffmpeg",
#                 conversion_start,
#                 error=exc,
#             )

#             raise

#         # ----------------------------------------------------
#         # Whisper transcription
#         # ----------------------------------------------------

#         segments = self.whisper_pool.transcribe(
#             samples,
#             timings_ms,
#         )

#         parts = []

#         for segment in segments:

#             text = getattr(
#                 segment,
#                 "text",
#                 "",
#             ).strip()

#             if text and not self._is_noise_marker(text):

#                 parts.append(text)

#         transcript = " ".join(parts).strip()

#         if not transcript:

#             trace_event(
#                 "transcription",
#                 "no_speech_detected",
#                 segment_count=len(segments),
#             )

#             raise NoSpeechError(
#                 "No speech recognized in this chunk."
#             )

#         trace_event(
#             "transcription",
#             "transcript_ready",
#             segment_count=len(segments),
#             transcript_characters=len(transcript),
#         )

#         return transcript

#     # ========================================================
#     # STAGE 2: TRANSCRIPT -> MULTILINGUAL TRANSLATION
#     # ========================================================

#     @staticmethod
#     def _extract_json(content: str) -> dict:

#         content = content.strip()

#         if content.startswith("```"):

#             lines = content.splitlines()[1:]

#             if lines and lines[-1].strip() == "```":

#                 lines = lines[:-1]

#             content = "\n".join(lines).strip()

#             if content.lower().startswith("json"):

#                 content = content[4:].strip()

#         try:

#             data = json.loads(content)

#         except json.JSONDecodeError as exc:

#             logger.error(
#                 "Invalid translation JSON: %s",
#                 content[:500],
#             )

#             raise RuntimeError(
#                 "OpenRouter did not return valid translation JSON."
#             ) from exc

#         if not isinstance(data, dict):

#             raise RuntimeError(
#                 "Translation response must be a JSON object."
#             )

#         return data

#     def translation(
#         self,
#         transcript: str,
#         target_languages: list[str],
#         timings_ms=None,
#         api_metrics=None,
#     ) -> dict[str, str]:

#         if not transcript or not transcript.strip():

#             raise ValueError(
#                 "Transcript cannot be empty."
#             )

#         if not target_languages:

#             raise ValueError(
#                 "At least one target language is required."
#             )

#         if timings_ms is None:
#             timings_ms = {}

#         if api_metrics is None:
#             api_metrics = {}

#         requested = {
#             code: Config.LANGUAGES[code]
#             for code in target_languages
#         }

#         # ----------------------------------------------------
#         # Build multilingual prompt
#         # ----------------------------------------------------

#         system_prompt = (
#             "Translate the user's English text into each of these "
#             f"languages (code: name): {json.dumps(requested)}. "
#             "Reply with ONLY a JSON object mapping every language code "
#             "to its translation string. Preserve meaning, names, numbers "
#             "and a natural spoken tone. No commentary, no Markdown."
#         )

#         payload = {

#             "model": Config.OPENROUTER_MODEL,

#             "messages": [
#                 {
#                     "role": "system",
#                     "content": system_prompt,
#                 },
#                 {
#                     "role": "user",
#                     "content": transcript,
#                 },
#             ],

#             "temperature": 0,

#             "response_format": {
#                 "type": "json_object",
#             },
#         }

#         # ----------------------------------------------------
#         # OpenRouter API request
#         # ----------------------------------------------------

#         request_start = trace_start(
#             "openrouter",
#             action="translation_request",
#             model=Config.OPENROUTER_MODEL,
#             target_languages=target_languages,
#             language_count=len(target_languages),
#         )

#         try:

#             response = self._session().post(
#                 Config.OPENROUTER_URL,
#                 json=payload,
#                 timeout=(
#                     Config.OPENROUTER_CONNECT_TIMEOUT,
#                     Config.OPENROUTER_READ_TIMEOUT,
#                 ),
#             )

#             timings_ms["openrouter_request_ms"] = _ms(
#                 request_start
#             )

#             trace_end(
#                 "openrouter",
#                 request_start,
#                 status=(
#                     "success" if response.ok else "http_error"
#                 ),
#                 http_status=response.status_code,
#                 response_ok=response.ok,
#             )

#         except Exception as exc:

#             timings_ms["openrouter_request_ms"] = _ms(
#                 request_start
#             )

#             trace_failed(
#                 "openrouter",
#                 request_start,
#                 error=exc,
#                 model=Config.OPENROUTER_MODEL,
#             )

#             raise

#         if not response.ok:

#             logger.error(
#                 "OpenRouter HTTP %s: %s",
#                 response.status_code,
#                 response.text[:500],
#             )

#             response.raise_for_status()

#         # ----------------------------------------------------
#         # Process API response
#         # ----------------------------------------------------

#         body = response.json()

#         api_metrics["reported_model"] = body.get(
#             "model"
#         )

#         usage = body.get("usage")

#         if isinstance(usage, dict):

#             api_metrics["usage"] = {
#                 key: usage[key]
#                 for key in (
#                     "prompt_tokens",
#                     "completion_tokens",
#                     "total_tokens",
#                     "cost",
#                 )
#                 if key in usage
#             }

#         try:

#             content = body[
#                 "choices"
#             ][0][
#                 "message"
#             ][
#                 "content"
#             ]

#         except (KeyError, IndexError, TypeError) as exc:

#             raise RuntimeError(
#                 "OpenRouter returned an unexpected response."
#             ) from exc

#         if not isinstance(content, str) or not content.strip():

#             raise RuntimeError(
#                 "OpenRouter returned empty content."
#             )

#         data = self._extract_json(content)

#         # ----------------------------------------------------
#         # Validate translations
#         # ----------------------------------------------------

#         translations = {}

#         for code in requested:

#             text = data.get(code)

#             if not isinstance(text, str) or not text.strip():

#                 raise RuntimeError(
#                     f"Translation missing or invalid for '{code}'."
#                 )

#             translations[code] = text.strip()

#         trace_event(
#             "translation",
#             "translations_ready",
#             languages=list(translations.keys()),
#             translation_count=len(translations),
#             translated_characters={
#                 code: len(text)
#                 for code, text in translations.items()
#             },
#         )

#         return translations

#     # ========================================================
#     # STAGE 3: CONCURRENT EDGE TTS
#     # ========================================================

#     async def _synthesize_language(
#         self,
#         language: str,
#         text: str,
#         transcript: str,
#         on_language_ready: Optional[LanguageCallback],
#     ) -> LanguageResult:

#         voice = Config.TTS_VOICES[language]

#         # ----------------------------------------------------
#         # Start individual language synthesis
#         # ----------------------------------------------------

#         start = trace_start(
#             "tts",
#             action="synthesis",
#             language=language,
#             voice=voice,
#             text_characters=len(text),
#         )

#         async def collect() -> bytes:

#             buffer = bytearray()

#             communicator = edge_tts.Communicate(
#                 text=text,
#                 voice=voice,
#             )

#             async for item in communicator.stream():

#                 if item["type"] == "audio":

#                     buffer.extend(item["data"])

#             return bytes(buffer)

#         # ----------------------------------------------------
#         # Generate audio
#         # ----------------------------------------------------

#         try:

#             audio = await asyncio.wait_for(
#                 collect(),
#                 timeout=Config.TTS_TIMEOUT,
#             )

#             if not audio:

#                 raise RuntimeError(
#                     "TTS returned empty audio."
#                 )

#             tts_duration = _ms(start)

#             result = LanguageResult(
#                 language=language,
#                 text=text,
#                 status="ok",
#                 audio=audio,
#                 tts_ms=tts_duration,
#             )

#             trace_end(
#                 "tts",
#                 start,
#                 language=language,
#                 voice=voice,
#                 audio_size_bytes=len(audio),
#                 text_characters=len(text),
#             )

#         except Exception as exc:

#             status_code = getattr(
#                 exc,
#                 "status",
#                 None,
#             )

#             reason = (
#                 f"{type(exc).__name__} (HTTP {status_code})"
#                 if status_code
#                 else (
#                     f"{type(exc).__name__}: "
#                     f"{str(exc)[:120]}"
#                 )
#             )

#             logger.warning(
#                 "TTS failed for '%s': %s",
#                 language,
#                 reason,
#             )

#             tts_duration = _ms(start)

#             result = LanguageResult(
#                 language=language,
#                 text=text,
#                 status="error",
#                 error=reason,
#                 tts_ms=tts_duration,
#             )

#             trace_failed(
#                 "tts",
#                 start,
#                 error=exc,
#                 language=language,
#                 voice=voice,
#             )

#         # ----------------------------------------------------
#         # Deliver language result immediately
#         # ----------------------------------------------------

#         if on_language_ready is not None:

#             callback_start = trace_start(
#                 "callback",
#                 action="language_result_delivery",
#                 language=language,
#                 tts_status=result.status,
#             )

#             try:

#                 await asyncio.to_thread(
#                     on_language_ready,
#                     transcript,
#                     result,
#                 )

#                 trace_end(
#                     "callback",
#                     callback_start,
#                     language=language,
#                     delivered=True,
#                 )

#             except Exception as exc:

#                 logger.exception(
#                     "on_language_ready callback failed for '%s'",
#                     language,
#                 )

#                 trace_failed(
#                     "callback",
#                     callback_start,
#                     error=exc,
#                     language=language,
#                     delivered=False,
#                 )

#         return result

#     # ========================================================
#     # CONCURRENT TTS EXECUTION
#     # ========================================================

#     def speech_synthesis(
#         self,
#         translations: dict[str, str],
#         timings_ms=None,
#         on_language_ready: Optional[LanguageCallback] = None,
#         transcript: str = "",
#     ) -> dict[str, LanguageResult]:

#         if not translations:

#             raise ValueError(
#                 "No translations were provided for synthesis."
#             )

#         if timings_ms is None:
#             timings_ms = {}

#         for code in translations:

#             if code not in Config.TTS_VOICES:

#                 raise ValueError(
#                     f"No TTS voice configured for '{code}'."
#                 )

#         # ----------------------------------------------------
#         # Run all language tasks concurrently
#         # ----------------------------------------------------

#         async def run_all():

#             trace_event(
#                 "tts_stage",
#                 "concurrent_tasks_started",
#                 languages=list(translations.keys()),
#                 task_count=len(translations),
#             )

#             return await asyncio.gather(*(
#                 self._synthesize_language(
#                     code,
#                     text,
#                     transcript,
#                     on_language_ready,
#                 )
#                 for code, text in translations.items()
#             ))

#         tts_start = trace_start(
#             "tts_stage",
#             action="concurrent_synthesis",
#             languages=list(translations.keys()),
#             language_count=len(translations),
#         )

#         try:

#             results = asyncio.run(run_all())

#             for result in results:

#                 timings_ms[
#                     f"tts_{result.language}_ms"
#                 ] = result.tts_ms

#             successful_languages = [
#                 result.language
#                 for result in results
#                 if result.status == "ok"
#             ]

#             failed_languages = [
#                 result.language
#                 for result in results
#                 if result.status == "error"
#             ]

#             trace_end(
#                 "tts_stage",
#                 tts_start,
#                 successful_languages=successful_languages,
#                 failed_languages=failed_languages,
#                 successful_count=len(successful_languages),
#                 failed_count=len(failed_languages),
#                 task_count=len(results),
#             )

#             return {
#                 result.language: result
#                 for result in results
#             }

#         except Exception as exc:

#             trace_failed(
#                 "tts_stage",
#                 tts_start,
#                 error=exc,
#             )

#             raise

#     # ========================================================
#     # COMPLETE PIPELINE
#     # ========================================================

#     def run(
#         self,
#         input_data: InputData,
#         on_language_ready: Optional[LanguageCallback] = None,
#     ) -> OutputData:

#         # ----------------------------------------------------
#         # Input validation
#         # ----------------------------------------------------

#         if not isinstance(input_data, InputData):

#             raise TypeError(
#                 "input_data must be an InputData instance."
#             )

#         if not input_data.audio:

#             raise ValueError(
#                 "Input audio cannot be empty."
#             )

#         languages: list[str] = []

#         for language in input_data.target_languages or []:

#             if not isinstance(language, str):

#                 raise ValueError(
#                     "Each target language must be a string."
#                 )

#             language = language.strip().lower()

#             if language not in Config.LANGUAGES:

#                 raise ValueError(
#                     f"Unsupported target language: {language}"
#                 )

#             if language not in languages:

#                 languages.append(language)

#         if not languages:

#             raise ValueError(
#                 "Target languages list cannot be empty."
#             )

#         # ----------------------------------------------------
#         # Create unique pipeline execution ID
#         # ----------------------------------------------------

#         pipeline_id = uuid.uuid4().hex[:12]

#         # Set the ID for this execution.
#         # Async tasks and asyncio.to_thread inherit this context.

#         context_token = _pipeline_trace_id.set(
#             pipeline_id
#         )

#         timings_ms: dict = {}
#         api_metrics: dict = {}

#         pipeline_start = time.perf_counter()

#         trace_event(
#             "pipeline",
#             "started",
#             audio_size_bytes=len(input_data.audio),
#             target_languages=languages,
#             language_count=len(languages),
#         )

#         try:

#             # ================================================
#             # STAGE 1: AUDIO -> TRANSCRIPT
#             # ================================================

#             transcript = self.acoustic_processing(
#                 input_data.audio,
#                 timings_ms=timings_ms,
#             )

#             # ================================================
#             # STAGE 2: TRANSCRIPT -> TRANSLATIONS
#             # ================================================

#             translation_start = time.perf_counter()

#             trace_event(
#                 "translation_stage",
#                 "started",
#                 target_languages=languages,
#             )

#             translations = self.translation(
#                 transcript,
#                 languages,
#                 timings_ms,
#                 api_metrics,
#             )

#             timings_ms[
#                 "translation_stage_total_ms"
#             ] = _ms(translation_start)

#             trace_end(
#                 "translation_stage",
#                 translation_start,
#                 translation_count=len(translations),
#                 languages=list(translations.keys()),
#             )

#             # ================================================
#             # STAGE 3: CONCURRENT TTS
#             # ================================================

#             tts_stage_start = time.perf_counter()

#             results = self.speech_synthesis(
#                 translations,
#                 timings_ms=timings_ms,
#                 on_language_ready=on_language_ready,
#                 transcript=transcript,
#             )

#             timings_ms[
#                 "tts_stage_total_ms"
#             ] = _ms(tts_stage_start)

#             # ================================================
#             # COLLECT SUCCESSFUL AUDIO
#             # ================================================

#             audio_by_language = {

#                 code: result.audio

#                 for code, result in results.items()

#                 if result.status == "ok"

#             }

#             # ================================================
#             # FINAL PIPELINE METRICS
#             # ================================================

#             timings_ms[
#                 "pipeline_total_ms"
#             ] = _ms(pipeline_start)

#             output = OutputData(

#                 transcript=transcript,

#                 translations=translations,

#                 output_audio_by_language=audio_by_language,

#                 language_results=results,

#                 timings_ms=dict(timings_ms),

#                 api_metrics=dict(api_metrics),

#                 status=(
#                     "completed"
#                     if len(audio_by_language) == len(results)
#                     else "partial" if audio_by_language
#                     else "tts_failed"
#                 ),

#             )

#             # ------------------------------------------------
#             # Final success trace
#             # ------------------------------------------------

#             trace_event(
#                 "pipeline",
#                 "completed",
#                 status=output.status,
#                 requested_languages=languages,
#                 successful_languages=list(
#                     audio_by_language.keys()
#                 ),
#                 failed_languages=[
#                     code
#                     for code, result in results.items()
#                     if result.status == "error"
#                 ],
#                 timings_ms=output.timings_ms,
#                 api_metrics=output.api_metrics,
#             )

#             logger.info(
#                 "PIPELINE_METRICS %s",
#                 json.dumps(
#                     {
#                         "pipeline_id": pipeline_id,
#                         "languages": languages,
#                         "status": output.status,
#                         "timings_ms": output.timings_ms,
#                         "api_metrics": output.api_metrics,
#                     },
#                     ensure_ascii=False,
#                 ),
#             )

#             return output

#         # ----------------------------------------------------
#         # Pipeline failure handling
#         # ----------------------------------------------------

#         except NoSpeechError as exc:

#             timings_ms[
#                 "pipeline_total_ms"
#             ] = _ms(pipeline_start)

#             trace_failed(
#                 "pipeline",
#                 pipeline_start,
#                 error=exc,
#                 status="no_speech",
#                 languages=languages,
#                 timings_ms=timings_ms,
#             )

#             raise

#         except Exception as exc:

#             timings_ms[
#                 "pipeline_total_ms"
#             ] = _ms(pipeline_start)

#             trace_failed(
#                 "pipeline",
#                 pipeline_start,
#                 error=exc,
#                 languages=languages,
#                 timings_ms=timings_ms,
#             )

#             logger.warning(
#                 "PIPELINE_FAILED %s",
#                 json.dumps(
#                     {
#                         "pipeline_id": pipeline_id,
#                         "languages": languages,
#                         "timings_ms": timings_ms,
#                         "error": str(exc)[:300],
#                     },
#                     ensure_ascii=False,
#                 ),
#             )

#             raise

#         finally:

#             # Restore the previous context.
#             # Important when pipeline executions are nested.

#             _pipeline_trace_id.reset(
#                 context_token
#             )
