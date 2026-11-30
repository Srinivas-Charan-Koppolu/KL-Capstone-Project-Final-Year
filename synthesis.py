
import asyncio
import time
import logging

import edge_tts

from config import Config


logger = logging.getLogger(__name__)


async def _synthesize_language(language_code, text):
    """
    Generate speech for one language.
    """

    voice = Config.TTS_VOICES.get(language_code)

    if not voice:
        raise ValueError(
            f"No TTS voice configured for language: {language_code}"
        )

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    audio_chunks = []

    async for chunk in communicate.stream():

        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])

    audio_data = b"".join(audio_chunks)

    if not audio_data:
        raise RuntimeError(
            f"Edge TTS returned empty audio for {language_code}."
        )

    return audio_data


async def _synthesize_with_timeout(language_code, text):
    """
    Apply a timeout to individual language synthesis.
    """

    return await asyncio.wait_for(
        _synthesize_language(language_code, text),
        timeout=Config.TTS_TIMEOUT
    )


async def _run_all(translations, on_language_ready=None):
    """
    Synthesize all target languages concurrently.

    A failure in one language does not stop other languages.
    """

    results = {}

    async def process_language(language_code, text):

        start_time = time.perf_counter()

        try:
            audio_data = await _synthesize_with_timeout(
                language_code,
                text
            )

            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2
            )

            result = {
                "status": "completed",
                "audio": audio_data,
                "elapsed_ms": elapsed_ms
            }

        except Exception as exc:

            logger.exception(
                "TTS failed for language %s",
                language_code
            )

            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2
            )

            result = {
                "status": "failed",
                "audio": None,
                "elapsed_ms": elapsed_ms,
                "error": str(exc)
            }

        results[language_code] = result

        # Deliver successful language results immediately.
        if (
            result["status"] == "completed"
            and on_language_ready is not None
        ):
            try:
                callback_result = on_language_ready(
                    language_code,
                    result["audio"],
                    result["elapsed_ms"]
                )

                if asyncio.iscoroutine(callback_result):
                    await callback_result

            except Exception:
                logger.exception(
                    "Language delivery callback failed: %s",
                    language_code
                )

    tasks = [
        process_language(language_code, text)
        for language_code, text in translations.items()
    ]

    await asyncio.gather(*tasks)

    return results


def synthesize(translations, on_language_ready=None):
    """
    Public synchronous interface for Edge TTS.

    Args:
        translations:
            Dictionary containing language codes and translated text.

        on_language_ready:
            Optional callback invoked as each language finishes.

    Returns:
        Dictionary containing audio and status for each language.
    """

    if not translations:
        return {}

    return asyncio.run(
        _run_all(
            translations,
            on_language_ready=on_language_ready
        )
    )
