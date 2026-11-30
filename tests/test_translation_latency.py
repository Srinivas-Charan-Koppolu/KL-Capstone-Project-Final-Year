
import csv
import json
import os
import time
import statistics
from datetime import datetime, timezone
from pathlib import Path


import requests


# ============================================================
# CONFIGURATION
# ============================================================


def load_environment_file():
    """Load variables from a local .env file if present."""
    dotenv_path = Path(__file__).resolve().parent / ".env"
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_environment_file()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_TIMEOUT = 120

MODELS = {
    "Nex-N2.5-Pro": "nex-agi/nex-n2.5-pro",
    "GPT-4o-mini": "openai/gpt-4o-mini",
}

# Nine measured requests for each model.
RUNS_PER_MODEL = 9

# Wait between requests to reduce rate-limit pressure.
DELAY_BETWEEN_REQUESTS_SECONDS = 2

# Preserve the transcript and target language from your code.
TRANSCRIPT = "Hello everyone. Welcome to our meeting."
TARGET_LANGUAGES = ["ml","te","ta","hi"]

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

OUTPUT_DIR = Path("translation_benchmark_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# TRANSLATION REQUEST
# ============================================================

def translate_and_measure(model_name, model_id, transcript, target_languages):
    """Execute one request and return its timing and metadata."""

    requested_codes = list(dict.fromkeys(
        code.strip().lower() for code in target_languages
    ))

    unsupported = [code for code in requested_codes if code not in LANGUAGES]
    if unsupported:
        raise ValueError(f"Unsupported languages: {unsupported}")

    language_description = json.dumps(
        {code: LANGUAGES[code] for code in requested_codes},
        ensure_ascii=False,
    )

    system_prompt = f"""
You are a multilingual translation engine.

Translate the supplied English transcript into every requested language.

Requested language codes and names:
{language_description}

Rules:
1. Return exactly one valid JSON object.
2. Use the requested language codes as JSON keys.
3. Each value must be a translated text string.
4. Include every requested language.
5. Do not include Markdown fences or explanations.
6. Preserve meaning, names, numbers, intent, and conversational tone.
7. Do not summarize or omit meaningful content.
8. Return natural translations suitable for speech.

Return only the JSON object.
""".strip()

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": transcript},
        ],
        "temperature": 0.2,

        # Request usage/cost metadata when supported by OpenRouter.
        "usage": {"include": True},
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    result = {
        "timestamp_utc": started_at,
        "model_name": model_name,
        "model_id": model_id,
        "transcript": transcript,
        "target_languages": ",".join(requested_codes),
        "latency_ms": "",
        "http_status": "",
        "success": False,
        "translated_text": "",
        "prompt_tokens": "",
        "completion_tokens": "",
        "total_tokens": "",
        "reported_cost_usd": "",
        "error": "",
    }

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=OPENROUTER_TIMEOUT,
        )

        result["http_status"] = response.status_code
        response.raise_for_status()

        response_data = response.json()
        content = response_data["choices"][0]["message"]["content"]

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty translation response")

        content = content.strip()

        # Tolerate optional Markdown code fences.
        if content.startswith("```"):
            lines = content.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()

        translations = json.loads(content)

        if not isinstance(translations, dict):
            raise ValueError("Response is not a JSON object")

        validated = {}
        for code in requested_codes:
            value = translations.get(code)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing translation for {code}")
            validated[code] = value.strip()

        result["translated_text"] = json.dumps(
            validated, ensure_ascii=False
        )
        result["success"] = True

        usage = response_data.get("usage") or {}
        for source_key, output_key in [
            ("prompt_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
            ("cost", "reported_cost_usd"),
        ]:
            value = usage.get(source_key)
            if value is not None:
                result[output_key] = value

    except requests.Timeout:
        result["error"] = "Request timed out"

    except requests.RequestException as exc:
        result["error"] = str(exc)

    except (ValueError, KeyError, IndexError, TypeError) as exc:
        result["error"] = f"Response processing error: {exc}"

    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"

    finally:
        # Includes receiving and validating the translation response.
        result["latency_ms"] = round(
            (time.perf_counter() - start) * 1000, 3
        )

    return result


# ============================================================
# STATISTICS
# ============================================================

def calculate_summary(rows):
    successful = [
        row for row in rows
        if row["success"] and row["latency_ms"] != ""
    ]

    latencies = [float(row["latency_ms"]) for row in successful]

    summary = {
        "model_name": rows[0]["model_name"],
        "model_id": rows[0]["model_id"],
        "attempted_runs": len(rows),
        "successful_runs": len(successful),
        "failed_runs": len(rows) - len(successful),
        "mean_latency_ms": "",
        "median_latency_ms": "",
        "min_latency_ms": "",
        "max_latency_ms": "",
        "stddev_latency_ms": "",
        "mean_reported_cost_usd": "",
        "total_reported_cost_usd": "",
    }

    if latencies:
        summary.update({
            "mean_latency_ms": round(statistics.mean(latencies), 3),
            "median_latency_ms": round(statistics.median(latencies), 3),
            "min_latency_ms": round(min(latencies), 3),
            "max_latency_ms": round(max(latencies), 3),
            "stddev_latency_ms": (
                round(statistics.stdev(latencies), 3)
                if len(latencies) >= 2 else 0
            ),
        })

    costs = []
    for row in successful:
        value = row["reported_cost_usd"]
        if value != "":
            try:
                costs.append(float(value))
            except (ValueError, TypeError):
                pass

    if costs:
        summary["mean_reported_cost_usd"] = round(
            statistics.mean(costs), 8
        )
        summary["total_reported_cost_usd"] = round(sum(costs), 8)

    return summary


# ============================================================
# BENCHMARK
# ============================================================

def main():
    if not OPENROUTER_API_KEY:
        raise SystemExit(
            "Missing OPENROUTER_API_KEY environment variable."
        )

    if not TRANSCRIPT.strip():
        raise SystemExit("TRANSCRIPT cannot be empty.")

    print("=" * 65)
    print("OPENROUTER TRANSLATION LATENCY BENCHMARK WITH MULTIPLE TRANSLATION TARGET LANGUAGES")
    print("=" * 65)
    print(f"Runs per model : {RUNS_PER_MODEL}")
    print(f"Transcript     : {TRANSCRIPT}")
    print(f"Target language: {TARGET_LANGUAGES}")
    print(f"Timeout        : {OPENROUTER_TIMEOUT}s")
    print()

    all_rows = []
    model_order = list(MODELS.items())

    # Alternate the order each round to reduce order-related bias.
    # Each model receives exactly RUNS_PER_MODEL attempts.
    for run_number in range(1, RUNS_PER_MODEL + 1):
        round_models = (
            model_order if run_number % 2 == 1
            else list(reversed(model_order))
        )

        print(f"\n--- Round {run_number}/{RUNS_PER_MODEL} ---")

        for model_name, model_id in round_models:
            print(f"{model_name}: sending request...")

            row = translate_and_measure(
                model_name=model_name,
                model_id=model_id,
                transcript=TRANSCRIPT,
                target_languages=TARGET_LANGUAGES,
            )

            row["run_number"] = run_number
            all_rows.append(row)

            status = "PASS" if row["success"] else "FAIL"
            print(
                f"  {status} | "
                f"{row['latency_ms']} ms | "
                f"HTTP {row['http_status']} | "
                f"tokens={row['total_tokens'] or 'not reported'}"
            )

            if row["reported_cost_usd"] != "":
                print(f"  Reported cost: ${row['reported_cost_usd']}")

            if row["error"]:
                print(f"  Error: {row['error']}")

            # Persist each result immediately in case execution stops.
            details_path = OUTPUT_DIR / "individual_runs.csv"
            fieldnames = list(all_rows[0].keys())

            with details_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(all_rows)

            time.sleep(DELAY_BETWEEN_REQUESTS_SECONDS)

    # Summary per model.
    summaries = []
    for model_name, _ in model_order:
        model_rows = [
            row for row in all_rows
            if row["model_name"] == model_name
        ]
        summaries.append(calculate_summary(model_rows))

    summary_path = OUTPUT_DIR / "summary.csv"
    with summary_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(summaries)

    # Comparison based on successful requests only.
    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for summary in summaries:
        print(f"\n{summary['model_name']}")
        for key in [
            "attempted_runs",
            "successful_runs",
            "failed_runs",
            "mean_latency_ms",
            "median_latency_ms",
            "min_latency_ms",
            "max_latency_ms",
            "stddev_latency_ms",
            "mean_reported_cost_usd",
            "total_reported_cost_usd",
        ]:
            print(f"  {key}: {summary[key]}")

    by_name = {s["model_name"]: s for s in summaries}
    nex = by_name["Nex-N2.5-Pro"]
    gpt = by_name["GPT-4o-mini"]

    if nex["mean_latency_ms"] != "" and gpt["mean_latency_ms"] != "":
        nex_mean = nex["mean_latency_ms"]
        gpt_mean = gpt["mean_latency_ms"]

        if nex_mean > 0:
            reduction = (nex_mean - gpt_mean) / nex_mean * 100
            print(f"\nGPT-4o-mini latency reduction: {reduction:.2f}%")

    print(f"\nIndividual results: {OUTPUT_DIR / 'individual_runs.csv'}")
    print(f"Summary results  : {summary_path}")
    print("\nBenchmark finished.")


if __name__ == "__main__":
    main()
