
import logging
import threading
import time

import numpy as np

from pywhispercpp.model import Model as WhisperModel

from config import Config
from audio_utils import decode_audio
from translation import translate, TranslationError
from synthesis import synthesize


logger = logging.getLogger(__name__)


# ==========================================================
# EXCEPTIONS
# ==========================================================

class NoSpeechError(Exception):
    """Raised when Whisper cannot detect meaningful speech."""
    pass


# ==========================================================
# DATA STRUCTURES
# ==========================================================

class InputData:

    def __init__(
        self,
        audio,
        target_languages,
        metadata=None
    ):
        self.audio = audio
        self.target_languages = target_languages
        self.metadata = metadata or {}


class LanguageResult:

    def __init__(
        self,
        language,
        text,
        audio=None,
        status="completed",
        timings=None,
        error=None
    ):
        self.language = language
        self.text = text
        self.audio = audio
        self.status = status
        self.timings = timings or {}
        self.error = error


class OutputData:

    def __init__(
        self,
        transcript,
        results,
        timings,
        status="completed",
        api_metrics=None
    ):
        self.transcript = transcript
        self.results = results
        self.timings = timings
        self.status = status
        self.api_metrics = api_metrics or {}


# ==========================================================
# WHISPER MODEL POOL
# ==========================================================

class WhisperPool:
    """
    Maintains a fixed number of Whisper model instances.

    Each transcription borrows one model instance.
    A model instance is never used by two threads simultaneously.
    """

    def __init__(self):

        self.models = []
        self.available = None

    def initialize(self):

        import queue

        self.available = queue.Queue()

        for index in range(Config.WHISPER_INSTANCES):

            logger.info(
                "Loading Whisper model instance %s/%s",
                index + 1,
                Config.WHISPER_INSTANCES
            )

            model = WhisperModel(
                Config.WHISPER_MODEL,
                n_threads=Config.WHISPER_THREADS
            )

            self.models.append(model)
            self.available.put(model)

        logger.info(
            "Whisper pool initialized with %s instances",
            len(self.models)
        )

    def transcribe(self, audio):

        if self.available is None:
            raise RuntimeError("Whisper pool is not initialized.")

        model = self.available.get()

        try:
            segments = model.transcribe(audio)

            text = " ".join(
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            )

            return text.strip()

        finally:
            self.available.put(model)


# ==========================================================
# PRECOMPUTATION
# ==========================================================

class PreCompute:
    """
    Performs startup checks and initializes shared resources.
    """

    def __init__(self):

        self.whisper_pool = WhisperPool()

    def run(self):

        logger.info("Starting speech engine initialization...")

        Config.validate()

        import shutil

        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "FFmpeg is not installed or not available in PATH."
            )

        self.whisper_pool.initialize()

        logger.info("Speech engine initialization completed.")

        return self


# ==========================================================
# SPEECH PROCESSING MODEL
# ==========================================================

class Model:

    def __init__(self, precompute):

        self.whisper_pool = precompute.whisper_pool

        self.local = threading.local()

    def _get_session(self):
        """
        Return one requests session per worker thread.
        """

        if not hasattr(self.local, "session"):

            import requests

            self.local.session = requests.Session()

        return self.local.session

    # ------------------------------------------------------
    # AUDIO DECODING
    # ------------------------------------------------------

    def preprocess_audio(self, audio_bytes):

        start = time.perf_counter()

        audio = decode_audio(audio_bytes)

        elapsed_ms = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        return audio, elapsed_ms

    # ------------------------------------------------------
    # WHISPER TRANSCRIPTION
    # ------------------------------------------------------

    def transcribe(self, audio):

        start = time.perf_counter()

        transcript = self.whisper_pool.transcribe(audio)

        elapsed_ms = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        if not transcript:
            raise NoSpeechError("No speech detected.")

        ignored_markers = [
            "[BLANK_AUDIO]",
            "(silence)",
            "[SILENCE]"
        ]

        if transcript.strip().upper() in [
            marker.upper() for marker in ignored_markers
        ]:
            raise NoSpeechError("No meaningful speech detected.")

        return transcript, elapsed_ms

    # ------------------------------------------------------
    # TRANSLATION
    # ------------------------------------------------------

    def translate(
        self,
        transcript,
        target_languages,
        timings_ms,
        api_metrics
    ):

        return translate(
            transcript=transcript,
            target_languages=target_languages,
            session=self._get_session(),
            timings_ms=timings_ms,
            api_metrics=api_metrics
        )

    # ------------------------------------------------------
    # SPEECH SYNTHESIS
    # ------------------------------------------------------

    def speech_synthesis(
        self,
        translations,
        on_language_ready=None
    ):

        return synthesize(
            translations,
            on_language_ready=on_language_ready
        )

    # ------------------------------------------------------
    # COMPLETE PIPELINE
    # ------------------------------------------------------

    def run(self, input_data, on_language_ready=None):

        total_start = time.perf_counter()

        timings = {}
        api_metrics = {}

        # Validate and remove duplicate languages.
        target_languages = list(
            dict.fromkeys(input_data.target_languages)
        )

        if not target_languages:
            raise ValueError("No target languages provided.")

        for language in target_languages:

            if language not in Config.LANGUAGES:
                raise ValueError(
                    f"Unsupported language: {language}"
                )

        # 1. Decode audio.
        audio, decode_time = self.preprocess_audio(
            input_data.audio
        )

        timings["audio_conversion"] = decode_time

        # 2. Transcribe using Whisper.
        transcript, whisper_time = self.transcribe(audio)

        timings["whisper"] = whisper_time

        # 3. Translate into all target languages.
        translations = self.translate(
            transcript,
            target_languages,
            timings,
            api_metrics
        )

        # 4. Generate translated audio concurrently.
        synthesis_results = self.speech_synthesis(
            translations,
            on_language_ready=on_language_ready
        )

        # 5. Build language results.
        results = {}

        for language in target_languages:

            synthesis = synthesis_results.get(language, {})

            status = synthesis.get("status", "failed")

            results[language] = LanguageResult(
                language=language,
                text=translations[language],
                audio=synthesis.get("audio"),
                status=status,
                timings={
                    "tts": synthesis.get("elapsed_ms", 0)
                },
                error=synthesis.get("error")
            )

        # 6. Calculate overall timings.
        timings["total"] = round(
            (time.perf_counter() - total_start) * 1000,
            2
        )

        completed_count = sum(
            1
            for result in results.values()
            if result.status == "completed"
        )

        if completed_count == len(results):
            overall_status = "completed"

        elif completed_count > 0:
            overall_status = "partial"

        else:
            overall_status = "tts_failed"

        return OutputData(
            transcript=transcript,
            results=results,
            timings=timings,
            status=overall_status,
            api_metrics=api_metrics
        )
