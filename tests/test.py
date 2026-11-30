import json
import time
import requests


OPENROUTER_API_KEY = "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"

OPENROUTER_MODEL = "nex-agi/nex-n2.5-pro"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
OPENROUTER_TIMEOUT = 120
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


def translation(
    transcript: str,
    target_languages: list[str],
) -> dict[str, str]:
    """
    Translate an English transcript into the requested languages.

    Prints the total translation processing time in milliseconds.
    Returns a dictionary containing the translated text.
    """

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    if not target_languages:
        raise ValueError("At least one target language is required.")

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "Set the OPENROUTER_API_KEY environment variable."
        )

    # Remove duplicates while preserving order.
    requested_codes = list(dict.fromkeys(
        language.strip().lower()
        for language in target_languages
    ))

    unsupported = [
        code for code in requested_codes
        if code not in LANGUAGES
    ]

    if unsupported:
        raise ValueError(
            f"Unsupported target languages: {unsupported}"
        )

    language_instructions = {
        code: LANGUAGES[code]
        for code in requested_codes
    }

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
6. Preserve the original meaning, names, numbers, intent,
   and conversational tone.
7. Do not summarize or omit meaningful content.
8. Return natural, fluent translations suitable for speech.

Return only the JSON object with the requested language codes.
""".strip()

    payload = {
        "model": OPENROUTER_MODEL,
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

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    # Start timing the complete translation operation.
    start_time = time.perf_counter()

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=OPENROUTER_TIMEOUT,
        )

        response.raise_for_status()
        response_data = response.json()

        content = response_data["choices"][0]["message"]["content"]

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "OpenRouter returned empty translation content."
            )

        content = content.strip()

        # Handle optional Markdown code fences.
        if content.startswith("```"):
            lines = content.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

            if content.lower().startswith("json"):
                content = content[4:].strip()

        translated_data = json.loads(content)

        if not isinstance(translated_data, dict):
            raise RuntimeError(
                "Translation response must be a JSON object."
            )

        translations = {}

        for language_code in requested_codes:
            translated_text = translated_data.get(language_code)

            if (
                not isinstance(translated_text, str)
                or not translated_text.strip()
            ):
                raise RuntimeError(
                    f"Missing or invalid translation for '{language_code}'."
                )

            translations[language_code] = translated_text.strip()

        # Print total time only after translations are ready.
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        print(f"\nTranslation completed in {elapsed_ms:.3f} ms")

        return translations

    except (requests.RequestException, json.JSONDecodeError, KeyError, IndexError) as exc:
        raise RuntimeError(
            f"Translation request failed: {exc}"
        ) from exc


def main():
    transcript = (
        "Hello everyone. Welcome to our meeting. "
    )

    print("Model:", OPENROUTER_MODEL)

    target_languages = ["ml"]

    print("Original transcript:")
    print(transcript)

    print("\nRequested languages:")
    print(", ".join(
        f"{code} ({LANGUAGES[code]})"
        for code in target_languages
    ))

    translations = translation(
        transcript=transcript,
        target_languages=target_languages,
    )

    print("\nTranslations:")

    for language_code, translated_text in translations.items():
        print(f"\n{LANGUAGES[language_code]} ({language_code}):")
        print(translated_text)


if __name__ == "__main__":
    for i in range(1):
        OPENROUTER_MODEL = "nex-agi/nex-n2.5-pro"
        main()
        OPENROUTER_MODEL = "openai/gpt-4o-mini"
        main()