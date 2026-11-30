
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


class Config:

    # ==================================================
    # APPLICATION
    # ==================================================

    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "5000"))
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"

    SECRET_KEY = os.getenv("SECRET_KEY", "development-secret-key")

    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB
    SOCKETIO_MAX_HTTP_BUFFER_SIZE = 2 * 1024 * 1024  # 2 MB

    MAIN_ROOM = os.getenv("MAIN_ROOM", "main_room")


    # ==================================================
    # WHISPER CONFIGURATION
    # ==================================================

    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

    # Number of Whisper model instances available
    WHISPER_INSTANCES = int(os.getenv("WHISPER_INSTANCES", "1"))

    # 0 means automatically determined by the library
    WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "0"))


    # ==================================================
    # OPENROUTER CONFIGURATION
    # ==================================================

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

    OPENROUTER_MODEL = os.getenv(
        "OPENROUTER_MODEL",
        "openai/gpt-4o-mini"
    )

    OPENROUTER_CONNECT_TIMEOUT = float(
        os.getenv("OPENROUTER_CONNECT_TIMEOUT", "5")
    )

    OPENROUTER_READ_TIMEOUT = float(
        os.getenv("OPENROUTER_READ_TIMEOUT", "20")
    )


    # ==================================================
    # EDGE TTS CONFIGURATION
    # ==================================================

    TTS_TIMEOUT = float(os.getenv("TTS_TIMEOUT", "10"))


    # ==================================================
    # JOB QUEUE CONFIGURATION
    # ==================================================

    JOB_WORKERS = int(os.getenv("JOB_WORKERS", "4"))

    JOB_QUEUE_MAX = int(os.getenv("JOB_QUEUE_MAX", "32"))

    JOB_MAX_WAIT_S = float(os.getenv("JOB_MAX_WAIT_S", "6"))


    # ==================================================
    # AUDIO CONFIGURATION
    # ==================================================

    AUDIO_SAMPLE_RATE = 16000
    AUDIO_CHANNELS = 1
    AUDIO_SAMPLE_WIDTH = 2  # 16-bit PCM


    # ==================================================
    # SUPPORTED LANGUAGES
    # ==================================================

    LANGUAGES = {
        "en": "English",
        "te": "Telugu",
        "hi": "Hindi",
        "ta": "Tamil",
        "kn": "Kannada",
        "ml": "Malayalam",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "ja": "Japanese",
        "zh": "Chinese"
    }


    # ==================================================
    # EDGE TTS VOICES
    # ==================================================

    TTS_VOICES = {
        "en": "en-US-AriaNeural",
        "te": "te-IN-ShrutiNeural",
        "hi": "hi-IN-SwaraNeural",
        "ta": "ta-IN-PallaviNeural",
        "kn": "kn-IN-SapnaNeural",
        "ml": "ml-IN-SobhanaNeural",
        "fr": "fr-FR-DeniseNeural",
        "de": "de-DE-KatjaNeural",
        "es": "es-ES-ElviraNeural",
        "ja": "ja-JP-NanamiNeural",
        "zh": "zh-CN-XiaoxiaoNeural"
    }


    # ==================================================
    # VALIDATION
    # ==================================================

    @classmethod
    def validate(cls):

        if not cls.OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. "
                "Add it to your .env file."
            )

        if cls.WHISPER_INSTANCES < 1:
            raise ValueError("WHISPER_INSTANCES must be at least 1.")

        if cls.JOB_WORKERS < 1:
            raise ValueError("JOB_WORKERS must be at least 1.")

        if cls.JOB_QUEUE_MAX < 1:
            raise ValueError("JOB_QUEUE_MAX must be at least 1.")

        if cls.JOB_MAX_WAIT_S <= 0:
            raise ValueError("JOB_MAX_WAIT_S must be positive.")

        if cls.TTS_TIMEOUT <= 0:
            raise ValueError("TTS_TIMEOUT must be positive.")

        if cls.OPENROUTER_CONNECT_TIMEOUT <= 0:
            raise ValueError("OPENROUTER_CONNECT_TIMEOUT must be positive.")

        if cls.OPENROUTER_READ_TIMEOUT <= 0:
            raise ValueError("OPENROUTER_READ_TIMEOUT must be positive.")

        if not cls.LANGUAGES:
            raise ValueError("At least one language must be configured.")

        if set(cls.LANGUAGES) != set(cls.TTS_VOICES):
            raise ValueError(
                "Every supported language must have a corresponding TTS voice."
            )

        return True
