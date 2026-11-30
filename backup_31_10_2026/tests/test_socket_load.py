
"""
test_socket_load.py

End-to-end Socket.IO concurrency and multilingual tests.

Tests the real running Flask-SocketIO application:
    input.wav -> Whisper ASR -> OpenRouter translation -> Edge TTS

Prerequisites:
    pip install "flask-socketio[client]" requests

Start the Flask application separately before running this file.

Examples:
    python test_socket_load.py
    python test_socket_load.py --scenario single
    python test_socket_load.py --scenario two-language
    python test_socket_load.py --scenario parallel
    python test_socket_load.py --scenario four-language
    python test_socket_load.py --scenario all-languages
    python test_socket_load.py --scenario repeat --repeats 3
    python test_socket_load.py --url http://127.0.0.1:5000
    python test_socket_load.py --audio input.wav

IMPORTANT:
    Each participant has exactly one registered target language.
    The number of distinct output languages is therefore limited
    by the languages registered by connected participants.
"""

import argparse
import base64
import csv
import json
import os
import queue
import statistics
import threading
import time
import uuid

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
import socketio


# ============================================================
# CONFIGURATION
# ============================================================

SERVER_URL = "http://127.0.0.1:5000"
AUDIO_FILE = Path(__file__).resolve().parent / "input.wav"
ROOM_ID = "main_room"

CONNECT_TIMEOUT_SECONDS = 15
REGISTRATION_TIMEOUT_SECONDS = 15
RESULT_TIMEOUT_SECONDS = 300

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

OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "test_results"


# ============================================================
# RESULT STORAGE
# ============================================================

class TestResults:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []

    def add(self, row):
        with self.lock:
            self.rows.append(dict(row))

    def save(self):
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = OUTPUT_DIRECTORY / f"results_{timestamp}.json"
        csv_path = OUTPUT_DIRECTORY / f"results_{timestamp}.csv"

        with self.lock:
            rows = list(self.rows)

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(rows, file, indent=2, ensure_ascii=False)

        if rows:
            with csv_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0].keys()),
                )
                writer.writeheader()
                writer.writerows(rows)

        print(f"\nJSON results: {json_path}")
        print(f"CSV results:  {csv_path}")


results = TestResults()


# ============================================================
# SOCKET PARTICIPANT
# ============================================================

class TestParticipant:
    """
    One independent Socket.IO client and registered participant.

    All server events are stored so that responses can be matched
    to the correct audio chunk and target language.
    """

    def __init__(self, name, target_language, server_url):
        self.name = name
        self.target_language = target_language
        self.server_url = server_url

        self.client = socketio.Client(
            reconnection=False,
            logger=False,
            engineio_logger=False,
        )

        self.events = queue.Queue()
        self.connected = threading.Event()
        self.registration_complete = threading.Event()

        self.registration = None
        self.connection_error = None

        self.client.on("connect", self._on_connect)
        self.client.on("connect_error", self._on_connect_error)
        self.client.on("disconnect", self._on_disconnect)

        self.client.on(
            "registration_result",
            self._on_registration_result,
        )
        self.client.on("room_status", self._on_room_status)
        self.client.on("chunk_result", self._on_chunk_result)
        self.client.on("translated_chunk", self._on_translated_chunk)
        self.client.on("chunk_error", self._on_chunk_error)

    def _on_connect(self):
        self.connected.set()
        print(f"[CONNECTED] {self.name}")

    def _on_connect_error(self, data):
        self.connection_error = str(data)
        print(f"[CONNECT ERROR] {self.name}: {data}")

    def _on_disconnect(self, *args):
        print(f"[DISCONNECTED] {self.name}")

    def _on_registration_result(self, data):
        self.registration = data
        self.registration_complete.set()
        self.events.put(("registration_result", data))

    def _on_room_status(self, data):
        self.events.put(("room_status", data))

    def _on_chunk_result(self, data):
        self.events.put(("chunk_result", data))

    def _on_translated_chunk(self, data):
        self.events.put(("translated_chunk", data))

    def _on_chunk_error(self, data):
        self.events.put(("chunk_error", data))

    def connect_and_register(self):
        print(
            f"[CONNECTING] {self.name}, "
            f"language={self.target_language}"
        )

        self.client.connect(
            self.server_url,
            wait_timeout=CONNECT_TIMEOUT_SECONDS,
            transports=["polling", "websocket"],
        )

        if not self.connected.wait(CONNECT_TIMEOUT_SECONDS):
            raise TimeoutError(
                f"{self.name}: Socket.IO connect event not received."
            )

        self.client.emit(
            "register",
            {
                "name": self.name,
                "target_language": self.target_language,
                "room_id": ROOM_ID,
            },
        )

        if not self.registration_complete.wait(
            REGISTRATION_TIMEOUT_SECONDS
        ):
            raise TimeoutError(
                f"{self.name}: Registration response timed out."
            )

        if not self.registration or not self.registration.get("success"):
            raise RuntimeError(
                f"{self.name}: Registration failed: "
                f"{self.registration}"
            )

        print(
            f"[REGISTERED] {self.name} | "
            f"language={self.registration.get('target_language')} | "
            f"room={self.registration.get('room_id')} | "
            f"participants={self.registration.get('participant_count')} | "
            f"required_languages="
            f"{self.registration.get('required_languages')}"
        )

    def send_audio(self, audio_base64, chunk_number, captured_at):
        """
        Emit an audio chunk without waiting for translation completion.
        """

        payload = {
            "room_id": ROOM_ID,
            "audio_base64": audio_base64,
            "chunk_number": chunk_number,
            "captured_at": captured_at,
            "elapsed_ms": 0,
        }

        self.client.emit("audio_chunk", payload)

    def wait_for_chunk(self, chunk_number, timeout_seconds):
        """
        Wait for this participant's output for a specific chunk.

        The server uses:
          chunk_result     for a sender's own registered language
          translated_chunk for other subscribers

        Events belonging to other chunks are retained.
        """

        deadline = time.monotonic() + timeout_seconds
        deferred_events = []

        try:
            while True:
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    return None

                try:
                    event_name, data = self.events.get(
                        timeout=min(remaining, 1.0)
                    )
                except queue.Empty:
                    continue

                if event_name == "chunk_error":
                    if data.get("chunk_number") == chunk_number:
                        return {
                            "_event": event_name,
                            **data,
                        }

                if event_name not in (
                    "chunk_result",
                    "translated_chunk",
                ):
                    continue

                if data.get("chunk_number") == chunk_number:
                    return {
                        "_event": event_name,
                        **data,
                    }

                deferred_events.append((event_name, data))

        finally:
            for event in deferred_events:
                self.events.put(event)

    def disconnect(self):
        try:
            if self.client.connected:
                self.client.disconnect()
        except Exception as exc:
            print(f"[CLEANUP WARNING] {self.name}: {exc}")


# ============================================================
# TEST RUNNER
# ============================================================

class SocketLoadTester:
    def __init__(self, server_url, audio_file):
        self.server_url = server_url.rstrip("/")
        self.audio_file = Path(audio_file)

        if not self.audio_file.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {self.audio_file}\n"
                "Pass the correct path using --audio."
            )

        self.audio_bytes = self.audio_file.read_bytes()

        if not self.audio_bytes:
            raise ValueError("The input audio file is empty.")

        self.audio_base64 = base64.b64encode(
            self.audio_bytes
        ).decode("ascii")

        self.counter_lock = threading.Lock()
        self.chunk_counter = 0

        print("\n" + "=" * 72)
        print("SOCKET.IO END-TO-END LOAD TEST")
        print("=" * 72)
        print(f"Server:      {self.server_url}")
        print(f"Audio:       {self.audio_file}")
        print(f"Audio bytes: {len(self.audio_bytes):,}")
        print(f"Room:        {ROOM_ID}")
        print("=" * 72)

    def next_chunk_number(self):
        with self.counter_lock:
            self.chunk_counter += 1
            return self.chunk_counter

    def check_server(self):
        """
        Verify that the HTTP application responds before opening sockets.

        Flask's root page may return 200 even though the page itself
        is not relevant to the socket test.
        """

        print("\n[CHECK] Checking HTTP server...")

        response = requests.get(
            self.server_url + "/",
            timeout=10,
        )

        print(f"[HTTP] Status: {response.status_code}")
        response.raise_for_status()

        print("[CHECK] HTTP server is reachable.")

    def create_participants(self, language_codes):
        """
        Connect and register all clients before sending audio.
        """

        participants = []

        try:
            for index, language in enumerate(language_codes, start=1):
                if language not in LANGUAGES:
                    raise ValueError(
                        f"Unsupported test language: {language}"
                    )

                participant = TestParticipant(
                    name=f"LoadTest-{index}-{language}",
                    target_language=language,
                    server_url=self.server_url,
                )

                participants.append(participant)
                participant.connect_and_register()

            # Give room status broadcasts a moment to arrive.
            time.sleep(0.5)

            return participants

        except Exception:
            self.close_participants(participants)
            raise

    @staticmethod
    def close_participants(participants):
        for participant in reversed(participants):
            participant.disconnect()

    def submit_and_measure(
        self,
        sender,
        expected_participants,
        chunk_number,
        scenario,
        submission_barrier=None,
    ):
        """
        Submit one real audio chunk and measure end-to-end output time.

        A parallel barrier synchronizes the client submissions. It
        does not bypass the backend model lock.
        """

        captured_at = datetime.now(timezone.utc).isoformat()

        if submission_barrier is not None:
            submission_barrier.wait(timeout=30)

        start = time.perf_counter()

        try:
            sender.send_audio(
                audio_base64=self.audio_base64,
                chunk_number=chunk_number,
                captured_at=captured_at,
            )
        except Exception as exc:
            row = {
                "scenario": scenario,
                "chunk_number": chunk_number,
                "sender": sender.name,
                "sender_language": sender.target_language,
                "status": "EMIT_FAILED",
                "latency_ms": None,
                "expected_outputs": len(expected_participants),
                "received_outputs": 0,
                "error": str(exc),
            }
            results.add(row)
            return row

        received = []
        errors = []

        # Each participant should receive this chunk in their
        # own registered language.
        for participant in expected_participants:
            response = participant.wait_for_chunk(
                chunk_number=chunk_number,
                timeout_seconds=RESULT_TIMEOUT_SECONDS,
            )

            if response is None:
                errors.append(
                    f"Timeout waiting for {participant.name} "
                    f"({participant.target_language})"
                )
                continue

            if response.get("_event") == "chunk_error":
                errors.append(
                    f"{participant.name}: "
                    f"{response.get('error', 'Unknown chunk error')}"
                )
                continue

            if response.get("target_language") != participant.target_language:
                errors.append(
                    f"Wrong language for {participant.name}: "
                    f"expected={participant.target_language}, "
                    f"actual={response.get('target_language')}"
                )
                continue

            if not response.get("transcript"):
                errors.append(
                    f"Missing transcript for {participant.name}"
                )
                continue

            if not response.get("translated_text"):
                errors.append(
                    f"Missing translated text for {participant.name}"
                )
                continue

            audio_b64 = response.get("audio_base64")

            if not isinstance(audio_b64, str) or not audio_b64:
                errors.append(
                    f"Missing generated audio for {participant.name}"
                )
                continue

            try:
                audio_bytes = base64.b64decode(
                    audio_b64,
                    validate=True,
                )

                if not audio_bytes:
                    errors.append(
                        f"Empty decoded audio for {participant.name}"
                    )
                    continue

            except Exception as exc:
                errors.append(
                    f"Invalid Base64 audio for {participant.name}: {exc}"
                )
                continue

            received.append({
                "participant": participant.name,
                "language": participant.target_language,
                "event": response.get("_event"),
                "transcript": response["transcript"],
                "translated_text": response["translated_text"],
                "audio_bytes": len(audio_bytes),
            })

        latency_ms = (time.perf_counter() - start) * 1000

        # Ensure all expected subscribers have a valid response.
        status = (
            "PASS"
            if len(received) == len(expected_participants) and not errors
            else "FAIL"
        )

        transcript = received[0]["transcript"] if received else ""

        print("\n" + "-" * 72)
        print(f"Scenario:       {scenario}")
        print(f"Chunk:          {chunk_number}")
        print(f"Sender:         {sender.name}")
        print(f"Sender language:{sender.target_language}")
        print(f"Latency:        {latency_ms:.2f} ms")
        print(f"Expected output: {len(expected_participants)}")
        print(f"Valid output:    {len(received)}")
        print(f"Status:          {status}")

        if transcript:
            print(f"Transcript:      {transcript}")

        for output in received:
            print(
                f"\n[{output['language']}] "
                f"{LANGUAGES[output['language']]}"
            )
            print(f"Event: {output['event']}")
            print(f"Text:  {output['translated_text']}")
            print(f"Audio: {output['audio_bytes']:,} bytes")

        for error in errors:
            print(f"[ERROR] {error}")

        row = {
            "scenario": scenario,
            "chunk_number": chunk_number,
            "sender": sender.name,
            "sender_language": sender.target_language,
            "status": status,
            "latency_ms": round(latency_ms, 3),
            "expected_outputs": len(expected_participants),
            "received_outputs": len(received),
            "errors": " | ".join(errors),
            "transcript": transcript,
        }

        results.add(row)
        return row

    def run_sequential(
        self,
        participants,
        count,
        scenario,
    ):
        """
        Sequential requests from one client.
        """

        print(f"\n[TEST] Sequential audio submissions: {scenario}")

        sender = participants[0]
        rows = []

        for index in range(count):
            chunk_number = self.next_chunk_number()

            row = self.submit_and_measure(
                sender=sender,
                expected_participants=participants,
                chunk_number=chunk_number,
                scenario=scenario,
            )

            rows.append(row)

        self.print_summary(scenario, rows)
        return rows

    def run_parallel(
        self,
        participants,
        count,
        scenario,
    ):
        """
        Start several audio submissions concurrently.

        The server still performs actual ASR, translation and TTS.
        Its model_lock will serialize model.run() calls.
        """

        print(f"\n[TEST] Parallel audio submissions: {scenario}")
        print(f"[TEST] Concurrent submissions: {count}")

        barrier = threading.Barrier(count)
        rows = []

        def submit(index):
            sender = participants[index % len(participants)]
            chunk_number = self.next_chunk_number()

            return self.submit_and_measure(
                sender=sender,
                expected_participants=participants,
                chunk_number=chunk_number,
                scenario=scenario,
                submission_barrier=barrier,
            )

        with ThreadPoolExecutor(max_workers=count) as executor:
            futures = [
                executor.submit(submit, index)
                for index in range(count)
            ]

            for future in as_completed(futures):
                try:
                    rows.append(future.result())
                except Exception as exc:
                    print(f"[TEST ERROR] Parallel task failed: {exc}")
                    rows.append({
                        "scenario": scenario,
                        "status": "TEST_ERROR",
                        "latency_ms": None,
                        "error": str(exc),
                    })

        self.print_summary(scenario, rows)
        return rows

    @staticmethod
    def print_summary(scenario, rows):
        latencies = [
            row["latency_ms"]
            for row in rows
            if row.get("latency_ms") is not None
        ]

        passed = sum(row.get("status") == "PASS" for row in rows)
        failed = len(rows) - passed

        print("\n" + "=" * 72)
        print(f"SUMMARY: {scenario}")
        print("=" * 72)
        print(f"Requests: {len(rows)}")
        print(f"Passed:   {passed}")
        print(f"Failed:   {failed}")

        if latencies:
            print(f"Minimum:  {min(latencies):.2f} ms")
            print(f"Maximum:  {max(latencies):.2f} ms")
            print(f"Mean:     {statistics.mean(latencies):.2f} ms")

            if len(latencies) > 1:
                print(f"Median:   {statistics.median(latencies):.2f} ms")

            if len(latencies) >= 2:
                print(
                    "P95:      "
                    f"{sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))]:.2f} ms"
                )

        print("=" * 72)

    # ========================================================
    # INDIVIDUAL TEST SCENARIOS
    # ========================================================

    def test_single_language(self, repeats=1):
        """
        Two socket clients, both registered for Telugu.
        Unique required-language set: te.
        """

        participants = self.create_participants(["te", "te"])

        try:
            return self.run_sequential(
                participants,
                repeats,
                "single-language-te",
            )
        finally:
            self.close_participants(participants)

    def test_two_languages(self, repeats=1):
        """
        Two socket clients:
            Client 1 -> Telugu
            Client 2 -> Hindi

        Unique required-language set: te, hi.
        """

        participants = self.create_participants(["te", "hi"])

        try:
            return self.run_sequential(
                participants,
                repeats,
                "two-language-te-hi",
            )
        finally:
            self.close_participants(participants)

    def test_parallel_same_language(self, concurrent_requests=2):
        """
        Two Telugu subscribers concurrently submit audio.

        Both output requests require Telugu TTS, but each submitted
        chunk is processed by the real backend pipeline.
        """

        participants = self.create_participants(["te", "te"])

        try:
            return self.run_parallel(
                participants,
                concurrent_requests,
                "parallel-te",
            )
        finally:
            self.close_participants(participants)

    def test_four_languages(self, concurrent_requests=2):
        """
        Four socket clients are required for four target languages:
            Telugu, Hindi, Malayalam, Tamil.

        Each client receives only its registered language.
        """

        participants = self.create_participants(
            ["te", "hi", "ml", "ta"]
        )

        try:
            return self.run_parallel(
                participants,
                concurrent_requests,
                "parallel-te-hi-ml-ta",
            )
        finally:
            self.close_participants(participants)

    def test_all_languages(self, concurrent_requests=1):
        """
        Eleven registered clients request all configured languages.

        WARNING: This is an expensive end-to-end test. Every chunk
        requires translation and TTS for all eleven languages.
        """

        participants = self.create_participants(list(LANGUAGES.keys()))

        try:
            return self.run_parallel(
                participants,
                concurrent_requests,
                "all-eleven-languages",
            )
        finally:
            self.close_participants(participants)

    def test_repeatability(self, repeats=3):
        """
        Repeat the same Telugu/Hindi scenario with fresh connections.
        """

        all_rows = []

        for index in range(repeats):
            print(f"\n[REPEAT] Run {index + 1}/{repeats}")

            participants = self.create_participants(["te", "hi"])

            try:
                rows = self.run_sequential(
                    participants,
                    count=1,
                    scenario=f"repeat-te-hi-{index + 1}",
                )
                all_rows.extend(rows)
            finally:
                self.close_participants(participants)

        self.print_summary("repeatability-overall", all_rows)
        return all_rows


# ============================================================
# COMMAND-LINE ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="End-to-end Flask-SocketIO audio load tester."
    )

    parser.add_argument(
        "--url",
        default=SERVER_URL,
        help="Running Flask server URL.",
    )

    parser.add_argument(
        "--audio",
        default=str(AUDIO_FILE),
        help="Path to input.wav.",
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "single",
            "two-language",
            "parallel",
            "four-language",
            "all-languages",
            "repeat",
            "all",
        ],
        default="all",
        help="Test scenario to execute.",
    )

    parser.add_argument(
        "--parallel",
        type=int,
        default=2,
        help="Number of concurrent audio submissions.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of sequential/repeated requests.",
    )

    args = parser.parse_args()

    if args.parallel < 1:
        parser.error("--parallel must be at least 1.")

    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")

    tester = SocketLoadTester(
        server_url=args.url,
        audio_file=args.audio,
    )

    try:
        tester.check_server()

        if args.scenario == "single":
            tester.test_single_language(args.repeats)

        elif args.scenario == "two-language":
            tester.test_two_languages(args.repeats)

        elif args.scenario == "parallel":
            tester.test_parallel_same_language(args.parallel)

        elif args.scenario == "four-language":
            tester.test_four_languages(args.parallel)

        elif args.scenario == "all-languages":
            tester.test_all_languages(args.parallel)

        elif args.scenario == "repeat":
            tester.test_repeatability(args.repeats)

        elif args.scenario == "all":
            # Start with inexpensive language coverage, then concurrency.
            tester.test_single_language(repeats=1)
            tester.test_two_languages(repeats=1)
            tester.test_parallel_same_language(
                concurrent_requests=args.parallel
            )
            tester.test_four_languages(
                concurrent_requests=args.parallel
            )

            print(
                "\n[INFO] Eleven-language testing is deliberately "
                "separate because it incurs substantial API/TTS cost."
            )

        print("\n[COMPLETE] Requested test scenarios finished.")

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Test stopped by user.")

    except Exception as exc:
        print(f"\n[FATAL TEST ERROR] {type(exc).__name__}: {exc}")
        raise

    finally:
        results.save()


if __name__ == "__main__":
    main()
