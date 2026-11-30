
import json
import re
import time

import requests

from config import Config


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class TranslationError(Exception):
    """Raised when translation fails."""
    pass


def _language_name(language_code):
    """
    Convert a language code into its readable language name.
    """

    language_name = Config.LANGUAGES.get(language_code)

    if not language_name:
        raise TranslationError(
            f"Unsupported target language: {language_code}"
        )

    return language_name


def _extract_json(content):
    """
    Extract JSON from the model response.
    Handles both normal JSON and fenced JSON responses.
    """

    content = content.strip()

    # Remove Markdown JSON code fences if present.
    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(r"\s*```$", "", content)

    try:
        return json.loads(content)

    except json.JSONDecodeError as exc:
        raise TranslationError(
            f"Invalid JSON received from translation model: {exc}"
        ) from exc


def translate(
    transcript,
    target_languages,
    session=None,
    timings_ms=None,
    api_metrics=None
):
    """
    Translate one English transcript into multiple target languages.

    Args:
        transcript:
            English transcription text.

        target_languages:
            List of language codes, for example ["te", "hi", "ta"].

        session:
            Optional requests.Session.
            Pass the thread-local session from the pipeline.

        timings_ms:
            Optional dictionary to record translation duration.

        api_metrics:
            Optional dictionary to record OpenRouter API metrics.

    Returns:
        Dictionary mapping language codes to translated text.

        Example:
        {
            "te": "మీరు ఎలా ఉన్నారు?",
            "hi": "आप कैसे हैं?"
        }
    """

    if not transcript or not transcript.strip():
        raise TranslationError("Cannot translate empty transcript.")

    # Remove duplicate languages while preserving order.
    target_languages = list(dict.fromkeys(target_languages))

    if not target_languages:
        raise TranslationError("No target languages were provided.")

    language_names = {
        code: _language_name(code)
        for code in target_languages
    }

    language_instructions = "\n".join(
        f'"{code}": Translate into {name}.'
        for code, name in language_names.items()
    )

    system_prompt = """
You are a professional multilingual speech translation engine.

The source text is always English.

Translate the given English text into every requested target language.

Rules:
1. Preserve the original meaning.
2. Use natural, conversational language.
3. Do not summarize or omit information.
4. Do not add explanations or extra content.
5. Preserve names, numbers, and important details.
6. Return ONLY a valid JSON object.
7. Use the requested language codes as JSON keys.
8. Every translation value must be a string.
"""

    user_prompt = f"""
Translate the following English text into these languages:

{language_instructions}

English text:
{transcript}

Return exactly this JSON structure, with all requested languages:

{{
    {", ".join(f'"{code}": "translated text"' for code in target_languages)}
}}
"""

    headers = {
        "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": Config.OPENROUTER_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "temperature": 0,
        "response_format": {
            "type": "json_object"
        }
    }

    timeout = (
        Config.OPENROUTER_CONNECT_TIMEOUT,
        Config.OPENROUTER_READ_TIMEOUT
    )

    client = session if session is not None else requests

    start_time = time.perf_counter()

    try:
        response = client.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=timeout
        )

        response.raise_for_status()

        response_data = response.json()

        content = response_data["choices"][0]["message"]["content"]

        translations = _extract_json(content)

    except requests.Timeout as exc:
        raise TranslationError(
            "OpenRouter translation request timed out."
        ) from exc

    except requests.RequestException as exc:
        raise TranslationError(
            f"OpenRouter API request failed: {exc}"
        ) from exc

    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise TranslationError(
            f"Unexpected OpenRouter response: {exc}"
        ) from exc

    except TranslationError:
        raise

    finally:
        elapsed_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        if timings_ms is not None:
            timings_ms["translation"] = elapsed_ms

    # Validate the returned translations.
    validated_translations = {}

    for language_code in target_languages:

        translated_text = translations.get(language_code)

        if not isinstance(translated_text, str):
            raise TranslationError(
                f"Missing or invalid translation for "
                f"{language_names[language_code]} ({language_code})."
            )

        translated_text = translated_text.strip()

        if not translated_text:
            raise TranslationError(
                f"Empty translation for {language_code}."
            )

        validated_translations[language_code] = translated_text

    # Record API usage information.
    if api_metrics is not None:

        usage = response_data.get("usage", {})

        api_metrics.update({
            "model": response_data.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens")
        })

    return validated_translations
