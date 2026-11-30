
import os
import asyncio
import shutil
import subprocess
import tempfile
import wave

import requests
import edge_tts

from dataclasses import dataclass, field
from pywhispercpp.model import Model as WhisperModel


# =========================================================
# CONFIG
# =========================================================

class Config:
    SAMPLE_RATE = 16000
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

    OPENROUTER_API_KEY = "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"
    OPENROUTER_MODEL = os.getenv(
        "OPENROUTER_MODEL",
        "nex-agi/nex-n2.5-pro"
    )
    OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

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

    VOICES = {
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


# =========================================================
# INPUT DATA
# =========================================================

@dataclass
class InputData:
    audio: bytes
    target_language: str = "te"


# =========================================================
# OUTPUT DATA
# Stores intermediate and final results
# =========================================================

@dataclass
class OutputData:
    original_audio: bytes = b""
    processed_audio: bytes = b""

    transcript: str = ""
    acoustic_features: dict = field(default_factory=dict)
    acoustic_tokens: list = field(default_factory=list)

    translated_text: str = ""
    output_audio: bytes = b""


# =========================================================
# PRECOMPUTE
# Loads models and validates dependencies once
# =========================================================

class PreCompute:

    def __init__(self):
        self.whisper_model = None
        self.openrouter_api_key = None
        self.openrouter_url = Config.OPENROUTER_URL
        self.http_session = requests.Session()

    def load_whisper(self):
        print("Loading Whisper model...")

        self.whisper_model = WhisperModel(
            Config.WHISPER_MODEL
        )

        print("Whisper model loaded.")

    def load_openrouter(self):
        self.openrouter_api_key = Config.OPENROUTER_API_KEY

        if not self.openrouter_api_key:
            raise RuntimeError(
                "Set the OPENROUTER_API_KEY environment variable."
            )

        print("OpenRouter configuration loaded.")

    def validate_ffmpeg(self):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "FFmpeg is not installed or is not available in PATH."
            )

        print("FFmpeg is available.")

    def run(self):
        self.validate_ffmpeg()
        self.load_whisper()
        self.load_openrouter()


# =========================================================
# MODEL
# Three processing functions + one pipeline function
# =========================================================

class Model:

    def __init__(self, precompute):
        self.precompute = precompute

    # -----------------------------------------------------
    # 1. AUDIO PROCESSING + TRANSCRIPTION
    # -----------------------------------------------------

    def acoustic_processing(self, input_data, output_data):
        print("Converting audio with FFmpeg...")

        wav_file = tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        )
        wav_path = wav_file.name
        wav_file.close()

        try:
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-i", "pipe:0",
                "-vn",
                "-ac", "1",
                "-ar", str(Config.SAMPLE_RATE),
                "-c:a", "pcm_s16le",
                wav_path,
            ]

            result = subprocess.run(
                command,
                input=input_data.audio,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "FFmpeg conversion failed: "
                    + result.stderr.decode(
                        "utf-8", errors="replace"
                    )
                )

            with open(wav_path, "rb") as file:
                output_data.processed_audio = file.read()

            with wave.open(wav_path, "rb") as wav:
                sample_rate = wav.getframerate()
                frame_count = wav.getnframes()
                channels = wav.getnchannels()
                duration = frame_count / sample_rate

            output_data.acoustic_features = {
                "sample_rate": sample_rate,
                "channels": channels,
                "duration_seconds": duration,
            }

            print("Transcribing audio with pywhispercpp...")

            segments = self.precompute.whisper_model.transcribe(
                wav_path
            )

            output_data.transcript = " ".join(
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            ).strip()

            # output is [BLANK_AUDIO]
            if not output_data.transcript or "[BLANK_AUDIO]" in output_data.transcript:
                raise RuntimeError(
                    "Whisper did not detect any speech."
                )

            print("Transcription completed.")
            print("Transcript:", output_data.transcript)

        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    # -----------------------------------------------------
    # 2. TRANSLATION THROUGH DIRECT HTTP
    # No OpenAI Python package required
    # -----------------------------------------------------

    def translation(self, input_data, output_data):
        print("Translating transcript...")

        target = input_data.target_language.strip().lower()

        target_language = Config.LANGUAGES.get(
            target, input_data.target_language
        )

        response = self.precompute.http_session.post(
            self.precompute.openrouter_url,
            headers={
                "Authorization": (
                    f"Bearer {self.precompute.openrouter_api_key}"
                ),
                "Content-Type": "application/json",
            },
            json={
                "model": Config.OPENROUTER_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the user's transcript into "
                            f"{target_language}. Preserve its meaning "
                            "and conversational tone. Return only "
                            "the translated text, without explanations. If no input text is provided, respond with an empty string."
                        ),
                    },
                    {
                        "role": "user",
                        "content": output_data.transcript,
                    },
                ],
                "temperature": 0.2,
            },
            timeout=60,
        )

        if not response.ok:
            raise RuntimeError(
                f"OpenRouter error ({response.status_code}): "
                f"{response.text}"
            )

        result = response.json()

        output_data.translated_text = (
            result["choices"][0]["message"]["content"] or ""
        ).strip()

        if not output_data.translated_text:
            raise RuntimeError(
                "The translation service returned empty text."
            )

        print("Translation completed.")
        print("Translated text:", output_data.translated_text)

    # -----------------------------------------------------
    # 3. SPEECH SYNTHESIS
    # -----------------------------------------------------

    def speech_synthesis(self, input_data, output_data):
        print("Generating speech with Edge TTS...")

        target = input_data.target_language.strip().lower()

        voice = Config.VOICES.get(
            target, Config.VOICES["en"]
        )

        async def generate_audio(path):
            communicate = edge_tts.Communicate(
                output_data.translated_text,
                voice
            )
            await communicate.save(path)

        mp3_file = tempfile.NamedTemporaryFile(
            suffix=".mp3",
            delete=False
        )
        mp3_path = mp3_file.name
        mp3_file.close()

        try:
            asyncio.run(generate_audio(mp3_path))

            with open(mp3_path, "rb") as file:
                output_data.output_audio = file.read()

            if not output_data.output_audio:
                raise RuntimeError(
                    "Speech synthesis returned empty audio."
                )

        finally:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)

        print("Speech synthesis completed.")

    # -----------------------------------------------------
    # PIPELINE
    # -----------------------------------------------------

    def run(self, input_data):
        output_data = OutputData(
            original_audio=input_data.audio
        )

        self.acoustic_processing(input_data, output_data)
        self.translation(input_data, output_data)
        self.speech_synthesis(input_data, output_data)

        return output_data


# =========================================================
# EXECUTION
# =========================================================

if __name__ == "__main__":

    precompute = PreCompute()
    precompute.run()

    model = Model(precompute)

    with open("input.wav", "rb") as file:
        audio_bytes = file.read()

    input_data = InputData(
        audio=audio_bytes,
        target_language="te",
    )

    output_data = model.run(input_data)

    with open("output.wav", "wb") as file:
        file.write(output_data.output_audio)

    print("\nPipeline completed successfully.")
    print("Transcript:", output_data.transcript)
    print("Translation:", output_data.translated_text)
    print("Output saved to output.wav")
