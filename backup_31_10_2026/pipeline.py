import time
import asyncio
import json
import logging
import os
import shutil
import subprocess
import tempfile

from dataclasses import dataclass, field
from typing import Optional

import edge_tts
import requests
from pywhispercpp.model import Model as WhisperModel


logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    SAMPLE_RATE = 16000
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

    OPENROUTER_API_KEY = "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"

    OPENROUTER_MODEL = os.getenv(
        "OPENROUTER_MODEL",
        "nex-agi/nex-n2.5-pro",
    ).strip()
    OPENROUTER_MODEL = "openai/gpt-4o-mini"

    OPENROUTER_URL = (
        "https://openrouter.ai/api/v1/chat/completions"
    )

    OPENROUTER_TIMEOUT = 120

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
# INPUT DATA
# ============================================================

@dataclass
class InputData:
    audio: bytes
    target_languages: list[str] = field(
        default_factory=lambda: ["te"]
    )


# ============================================================
# OUTPUT DATA
# ============================================================

@dataclass
class OutputData:
    transcript: str = ""
    translations: dict[str, str] = field(
        default_factory=dict
    )
    output_audio_by_language: dict[str, bytes] = field(
        default_factory=dict
    )
    timings_ms: dict[str, float] = field(
        default_factory=dict
    )
    api_metrics: dict = field(
        default_factory=dict
    )

# ============================================================
# PRECOMPUTATION / RESOURCE INITIALIZATION
# ============================================================

class PreCompute:
    def __init__(self):
        self.whisper_model = None
        self.http_session = None

    def run(self):
        """
        Load shared resources once when the application starts.
        """

        if not Config.OPENROUTER_API_KEY:
            raise RuntimeError(
                "OPENROUTER_API_KEY is missing. "
                "Set it as an environment variable."
            )

        if not Config.OPENROUTER_MODEL:
            raise RuntimeError(
                "OPENROUTER_MODEL is not configured."
            )

        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "FFmpeg was not found. Install FFmpeg "
                "and make sure it is available on PATH."
            )

        logger.info(
            "Loading Whisper model: %s",
            Config.WHISPER_MODEL,
        )

        self.whisper_model = WhisperModel(
            Config.WHISPER_MODEL
        )

        self.http_session = requests.Session()
        self.http_session.headers.update({
            "Authorization": (
                f"Bearer {Config.OPENROUTER_API_KEY}"
            ),
            "Content-Type": "application/json",
        })

        logger.info("Pipeline resources initialized.")

        return self


# ============================================================
# PIPELINE MODEL
# ============================================================

class Model:
    def __init__(self, precompute: PreCompute):
        if precompute.whisper_model is None:
            raise RuntimeError(
                "PreCompute.run() must be called first."
            )

        if precompute.http_session is None:
            raise RuntimeError(
                "OpenRouter HTTP session is not initialized."
            )

        self.whisper_model = precompute.whisper_model
        self.http_session = precompute.http_session

    # --------------------------------------------------------
    # STEP 1: AUDIO -> ENGLISH TRANSCRIPT
    # --------------------------------------------------------


    def acoustic_processing(
        self,
        audio: bytes,
        timings_ms=None,
    ) -> str:
        """
        Convert audio to WAV and transcribe it with Whisper.
        Optionally records conversion and transcription timings.
        """

        if not audio:
            raise ValueError("Audio data is empty.")

        if timings_ms is None:
            timings_ms = {}

        wav_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False,
            ) as temp_file:
                wav_path = temp_file.name

            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                "pipe:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(Config.SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                wav_path,
            ]

            conversion_start = time.perf_counter()

            result = subprocess.run(
                command,
                input=audio,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            timings_ms["audio_conversion_ms"] = round(
                (time.perf_counter() - conversion_start) * 1000,
                3,
            )

            if result.returncode != 0:
                error_message = result.stderr.decode(
                    "utf-8",
                    errors="replace",
                )

                raise RuntimeError(
                    f"FFmpeg audio conversion failed: "
                    f"{error_message}"
                )

            transcription_start = time.perf_counter()

            segments = self.whisper_model.transcribe(wav_path)

            transcript_parts = []

            for segment in segments:
                text = getattr(segment, "text", "").strip()

                if text:
                    transcript_parts.append(text)

            transcript = " ".join(transcript_parts).strip()

            timings_ms["whisper_transcription_ms"] = round(
                (time.perf_counter() - transcription_start) * 1000,
                3,
            )

            if not transcript:
                raise ValueError(
                    "Whisper could not recognize speech "
                    "in the supplied audio."
                )

            logger.info(
                "ASR complete | conversion_ms=%.3f | "
                "whisper_ms=%.3f | transcript_chars=%d",
                timings_ms["audio_conversion_ms"],
                timings_ms["whisper_transcription_ms"],
                len(transcript),
            )

            return transcript

        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    logger.warning(
                        "Could not remove temporary WAV file."
                    )

    # --------------------------------------------------------
    # STEP 2: ENGLISH TRANSCRIPT -> MULTILINGUAL TRANSLATIONS
    # --------------------------------------------------------

    def translation(
        self,
        transcript: str,
        target_languages: list[str],
        timings_ms=None,
        api_metrics=None,
    ) -> dict[str, str]:
        """
        Translate the transcript into every requested language.

        Returns:
            {
                "te": "Telugu translation",
                "hi": "Hindi translation"
            }
        """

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

        language_instructions = {
            code: Config.LANGUAGES[code]
            for code in target_languages
        }

        requested_codes = list(language_instructions.keys())

        language_description = json.dumps(
            language_instructions,
            ensure_ascii=False,
        )

        system_prompt = f"""
You are a multilingual translation engine.

Translate the supplied English transcript into every
requested target language.

Requested language codes and names:
{language_description}

Rules:
1. Return exactly one valid JSON object.
2. Use the requested language codes as JSON keys.
3. Each value must be a translated text string.
4. Include every requested language code.
5. Do not include Markdown fences or explanations.
6. Do not add introductions or commentary.
7. Preserve the original meaning, names, numbers,
   intent, and conversational tone.
8. Do not summarize or omit meaningful content.
9. Return natural, fluent translations appropriate
   for spoken conversation.

Expected JSON structure:
{{
  "te": "Telugu translation",
  "hi": "Hindi translation"
}}

The example keys above are illustrative.
Return the actual requested language codes.
""".strip()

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
            "temperature": 0.2,
        }

        request_start = time.perf_counter()

        response = self.http_session.post(
            Config.OPENROUTER_URL,
            json=payload,
            timeout=Config.OPENROUTER_TIMEOUT,
        )

        timings_ms["openrouter_request_ms"] = round(
            (time.perf_counter() - request_start) * 1000,
            3,
        )

        if not response.ok:
            logger.error(
                "OpenRouter returned HTTP %s: %s",
                response.status_code,
                response.text[:1000],
            )

            response.raise_for_status()

        decode_start = time.perf_counter()

        response_data = response.json()

        timings_ms["openrouter_response_decode_ms"] = round(
            (time.perf_counter() - decode_start) * 1000,
            3,
        )

        api_metrics["reported_model"] = response_data.get("model")

        usage = response_data.get("usage")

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
            content = response_data["choices"][0][
                "message"
            ]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "OpenRouter returned an unexpected response."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "OpenRouter returned empty translation content."
            )

        # Handle a model that surrounds JSON with code fences.
        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

            if content.lower().startswith("json"):
                content = content[4:].strip()

        parse_start = time.perf_counter()
        
        try:
            translated_data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.error(
                "OpenRouter returned invalid JSON: %s",
                content[:1000],
            )

            raise RuntimeError(
                "OpenRouter did not return valid translation JSON."
            ) from exc

        if not isinstance(translated_data, dict):
            raise RuntimeError(
                "Translation response must be a JSON object."
            )

        translations = {}

        for language_code in requested_codes:
            translated_text = translated_data.get(
                language_code
            )

            if (
                not isinstance(translated_text, str)
                or not translated_text.strip()
            ):
                raise RuntimeError(
                    "Translation missing or invalid for "
                    f"language '{language_code}'."
                )

            translations[language_code] = (
                translated_text.strip()
            )

        logger.info(
            "Translations completed for languages: %s",
            requested_codes,
        )

        timings_ms["translation_parse_and_validation_ms"] = round(
            (time.perf_counter() - parse_start) * 1000,
            3,
        )

        return translations

    # --------------------------------------------------------
    # STEP 3: TRANSLATED TEXT -> LANGUAGE-SPECIFIC AUDIO
    # --------------------------------------------------------

    async def _synthesize_audio_async(
        self,
        text: str,
        voice: str,
        output_path: str,
    ):
        communicator = edge_tts.Communicate(
            text=text,
            voice=voice,
        )

        await communicator.save(output_path)

    def speech_synthesis(
        self,
        translations: dict[str, str],
        timings_ms=None,
    ) -> dict[str, bytes]:
        """
        Generate one audio file per translated language.

        Returns:
            {
                "te": b"...MP3 bytes...",
                "hi": b"...MP3 bytes..."
            }
        """

        if not translations:
            raise ValueError(
                "No translations were provided for synthesis."
            )

        if timings_ms is None:
            timings_ms = {}

        audio_by_language = {}

        for language_code, translated_text in translations.items():
            if language_code not in Config.TTS_VOICES:
                raise ValueError(
                    f"No TTS voice configured for "
                    f"'{language_code}'."
                )

            if not translated_text.strip():
                raise ValueError(
                    f"Translated text for '{language_code}' is empty."
                )

            voice = Config.TTS_VOICES[language_code]
            output_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".mp3",
                    delete=False,
                ) as temp_file:
                    output_path = temp_file.name

                tts_start = time.perf_counter()

                asyncio.run(
                    self._synthesize_audio_async(
                        text=translated_text,
                        voice=voice,
                        output_path=output_path,
                    )
                )

                timings_ms[
                    f"tts_{language_code}_ms"
                ] = round(
                    (time.perf_counter() - tts_start) * 1000,
                    3,
                )

                with open(output_path, "rb") as audio_file:
                    audio_bytes = audio_file.read()

                if not audio_bytes:
                    raise RuntimeError(
                        f"TTS generated empty audio for "
                        f"'{language_code}'."
                    )

                audio_by_language[language_code] = audio_bytes

                logger.info(
                    "TTS completed for %s using %s",
                    language_code,
                    voice,
                )

            finally:
                if (
                    output_path
                    and os.path.exists(output_path)
                ):
                    try:
                        os.remove(output_path)
                    except OSError:
                        logger.warning(
                            "Could not remove temporary "
                            "TTS file for %s.",
                            language_code,
                        )

        return audio_by_language

    # --------------------------------------------------------
    # STEP 4: COMPLETE PIPELINE
    # --------------------------------------------------------


    def run(self, input_data: InputData) -> OutputData:
        """
        Run ASR, hosted translation, and TTS while collecting
        stage-level timing and available API usage metadata.
        """

        if not isinstance(input_data, InputData):
            raise TypeError(
                "input_data must be an InputData instance."
            )

        if not input_data.audio:
            raise ValueError("Input audio cannot be empty.")

        if not input_data.target_languages:
            raise ValueError(
                "Target languages list cannot be empty."
            )

        target_languages = []
        seen_languages = set()

        for language in input_data.target_languages:
            if not isinstance(language, str):
                raise ValueError(
                    "Each target language must be a string."
                )

            language = language.strip().lower()

            if language not in Config.LANGUAGES:
                raise ValueError(
                    f"Unsupported target language: {language}"
                )

            if language not in seen_languages:
                target_languages.append(language)
                seen_languages.add(language)

        timings_ms = {}
        api_metrics = {}

        pipeline_start = time.perf_counter()

        try:
            transcript = self.acoustic_processing(
                input_data.audio,
                timings_ms=timings_ms,
            )

            print(
                "PIPELINE_METRICS | %s",
                json.dumps(
                    {
                        "timings_ms": timings_ms,
                        "api_metrics": api_metrics,
                        "target_languages": target_languages,
                        "input_audio_bytes": len(input_data.audio),
                    },
                    ensure_ascii=False,
                ),
            )


            translation_start = time.perf_counter()

            translations = self.translation(
                transcript=transcript,
                target_languages=target_languages,
                timings_ms=timings_ms,
                api_metrics=api_metrics,
            )

            timings_ms["translation_stage_total_ms"] = round(
                (time.perf_counter() - translation_start) * 1000,
                3,
            )

            print(
                "PIPELINE_METRICS | %s",
                json.dumps(
                    {
                        "timings_ms": timings_ms,
                        "api_metrics": api_metrics,
                        "target_languages": target_languages,
                        "input_audio_bytes": len(input_data.audio),
                    },
                    ensure_ascii=False,
                ),
            )


            tts_start = time.perf_counter()

            audio_by_language = self.speech_synthesis(
                translations,
                timings_ms=timings_ms,
            )

            timings_ms["tts_stage_total_ms"] = round(
                (time.perf_counter() - tts_start) * 1000,
                3,
            )

            print(
                "PIPELINE_METRICS | %s",
                json.dumps(
                    {
                        "timings_ms": timings_ms,
                        "api_metrics": api_metrics,
                        "target_languages": target_languages,
                        "input_audio_bytes": len(input_data.audio),
                    },
                    ensure_ascii=False,
                ),
            )


            output_data = OutputData(
                transcript=transcript,
                translations=translations,
                output_audio_by_language=audio_by_language,
                timings_ms=timings_ms.copy(),
                api_metrics=api_metrics.copy(),
            )

            return output_data

        finally:
            timings_ms["pipeline_total_ms"] = round(
                (time.perf_counter() - pipeline_start) * 1000,
                3,
            )

            print(
                "PIPELINE_METRICS | %s",
                json.dumps(
                    {
                        "timings_ms": timings_ms,
                        "api_metrics": api_metrics,
                        "target_languages": target_languages,
                        "input_audio_bytes": len(input_data.audio),
                    },
                    ensure_ascii=False,
                ),
            )
