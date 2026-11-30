"""
full_test.py
------------
Load test for the multilingual live audio translation server.

Simulates 10 independent Socket.IO participants. Each participant registers
in main_room and submits 5 requests using input.wav (50 requests total).

Run this script while app.py is already running.

Dependencies:
    pip install "python-socketio[client]" requests

Usage:
    python full_test.py
    python full_test.py --url http://127.0.0.1:5000
    python full_test.py --users 10 --requests-per-user 5 --timeout 600
    python full_test.py --audio path/to/input.wav --room main_room

The script imports Config from pipeline.py to obtain the server's supported
language codes. It does NOT import app.py or initialize another server/model.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import socketio

try:
    from pipeline import Config
except Exception as exc:
    raise SystemExit(
        "Could not import Config from pipeline.py. Run this script from "
        "the project directory and make sure the project's dependencies "
        f"are installed.\nOriginal error: {exc}"
    )


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("full_test")


# ---------------------------------------------------------------------
# Shared test state
# ---------------------------------------------------------------------

class TestState:
    """Thread-safe aggregation of request and delivery events."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)

        self.expected_chunk_ids: set[str] = set()
        self.sent_at: dict[str, float] = {}
        self.sent_by: dict[str, str] = {}

        # One terminal state per submitted chunk: chunk_complete or chunk_error.
        self.terminal: dict[str, dict[str, Any]] = {}

        self.event_counts: dict[str, int] = {
            "chunk_complete": 0,
            "chunk_error": 0,
            "chunk_result": 0,
            "translated_chunk": 0,
        }

        self.registration_results: dict[str, dict[str, Any]] = {}
        self.send_errors: list[dict[str, Any]] = []
        self.unexpected_events: list[dict[str, Any]] = []

    def register_expected(self, chunk_id: str, user_name: str) -> None:
        with self.lock:
            self.expected_chunk_ids.add(chunk_id)
            self.sent_by[chunk_id] = user_name

    def mark_sent(self, chunk_id: str) -> None:
        with self.lock:
            self.sent_at[chunk_id] = time.monotonic()

    def record_event(
        self,
        event_name: str,
        payload: Any,
        receiving_user: str,
    ) -> None:
        payload = payload if isinstance(payload, dict) else {}

        with self.condition:
            self.event_counts[event_name] = (
                self.event_counts.get(event_name, 0) + 1
            )

            chunk_id = payload.get("chunk_id")

            if event_name in ("chunk_complete", "chunk_error"):
                if chunk_id in self.expected_chunk_ids:
                    # The first terminal event wins. A failed job can notify
                    # multiple room participants, so duplicate errors are
                    # possible from the perspective of the whole test.
                    if chunk_id not in self.terminal:
                        self.terminal[chunk_id] = {
                            "event": event_name,
                            "status": payload.get("status"),
                            "error": payload.get("error"),
                            "user": self.sent_by.get(chunk_id),
                            "received_by": receiving_user,
                            "received_at": datetime.now(
                                timezone.utc
                            ).isoformat(),
                            "received_monotonic": time.monotonic(),
                            "payload": payload,
                        }
                    self.condition.notify_all()

            elif chunk_id and chunk_id not in self.expected_chunk_ids:
                self.unexpected_events.append({
                    "event": event_name,
                    "received_by": receiving_user,
                    "chunk_id": chunk_id,
                })

    def record_registration(
        self, user_name: str, payload: dict[str, Any]
    ) -> None:
        with self.lock:
            self.registration_results[user_name] = payload

    def record_send_error(
        self, user_name: str, chunk_id: str, error: str
    ) -> None:
        with self.lock:
            self.send_errors.append({
                "user": user_name,
                "chunk_id": chunk_id,
                "error": error,
            })
            # A local send failure is terminal for this request too.
            if chunk_id not in self.terminal:
                self.terminal[chunk_id] = {
                    "event": "client_send_error",
                    "status": "failed",
                    "error": error,
                    "user": user_name,
                    "received_by": user_name,
                    "received_at": datetime.now(timezone.utc).isoformat(),
                    "received_monotonic": time.monotonic(),
                    "payload": {},
                }
            self.condition.notify_all()

    def wait_for_all(self, expected_count: int, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while len(self.terminal) < expected_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.condition.wait(timeout=remaining)
            return True

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "expected_chunk_ids": sorted(self.expected_chunk_ids),
                "sent_at": dict(self.sent_at),
                "sent_by": dict(self.sent_by),
                "terminal": dict(self.terminal),
                "event_counts": dict(self.event_counts),
                "registration_results": dict(self.registration_results),
                "send_errors": list(self.send_errors),
                "unexpected_events": list(self.unexpected_events),
            }


# ---------------------------------------------------------------------
# Socket.IO virtual participant
# ---------------------------------------------------------------------

class VirtualParticipant:
    def __init__(
        self,
        user_number: int,
        server_url: str,
        room_id: str,
        target_language: str,
        state: TestState,
    ) -> None:
        self.user_number = user_number
        self.name = f"LOAD_TEST_USER_{user_number:02d}"
        self.server_url = server_url
        self.room_id = room_id
        self.target_language = target_language
        self.state = state

        self.client = socketio.Client(
            reconnection=False,
            logger=False,
            engineio_logger=False,
        )

        self.registration_event = threading.Event()
        self.registration_payload: dict[str, Any] | None = None
        self.connected = False

        self._install_handlers()

    def _install_handlers(self) -> None:
        @self.client.event
        def connect():
            self.connected = True
            log.info("[%s] Socket connected", self.name)

        @self.client.event
        def disconnect():
            self.connected = False
            log.info("[%s] Socket disconnected", self.name)

        @self.client.on("registration_result")
        def on_registration_result(payload):
            payload = payload if isinstance(payload, dict) else {}
            self.registration_payload = payload
            self.state.record_registration(self.name, payload)
            self.registration_event.set()

            if payload.get("success"):
                log.info(
                    "[%s] Registered | language=%s | participants=%s",
                    self.name,
                    self.target_language,
                    payload.get("participant_count"),
                )
            else:
                log.error(
                    "[%s] Registration failed: %s",
                    self.name,
                    payload.get("error"),
                )

        @self.client.on("chunk_complete")
        def on_chunk_complete(payload):
            self.state.record_event(
                "chunk_complete", payload, self.name
            )

        @self.client.on("chunk_error")
        def on_chunk_error(payload):
            self.state.record_event(
                "chunk_error", payload, self.name
            )

        @self.client.on("chunk_result")
        def on_chunk_result(payload):
            self.state.record_event(
                "chunk_result", payload, self.name
            )

        @self.client.on("translated_chunk")
        def on_translated_chunk(payload):
            self.state.record_event(
                "translated_chunk", payload, self.name
            )

    def connect_and_register(self, timeout_s: float = 20.0) -> None:
        self.client.connect(
            self.server_url,
            wait_timeout=timeout_s,
        )

        if not self.connected:
            raise RuntimeError(f"{self.name} did not connect.")

        self.client.emit(
            "register",
            {
                "name": self.name,
                "target_language": self.target_language,
                "room_id": self.room_id,
            },
        )

        if not self.registration_event.wait(timeout=timeout_s):
            raise TimeoutError(
                f"{self.name}: timed out waiting for registration_result."
            )

        if not self.registration_payload or not self.registration_payload.get(
            "success"
        ):
            reason = (
                self.registration_payload.get("error")
                if self.registration_payload else "No registration response"
            )
            raise RuntimeError(f"{self.name}: registration failed: {reason}")

    def send_audio_request(
        self,
        audio_base64: str,
        request_number: int,
        run_id: str,
    ) -> str:
        chunk_id = (
            f"{self.name}_{request_number:03d}_{run_id}"
        )

        # Register the expected ID before emitting. This avoids a race where
        # a fast server response arrives before the client records the ID.
        self.state.register_expected(chunk_id, self.name)

        payload = {
            "room_id": self.room_id,
            "audio_base64": audio_base64,
            "chunk_number": request_number,
            "chunk_id": chunk_id,
            "sequence_number": request_number,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": 0,
        }

        try:
            self.state.mark_sent(chunk_id)
            self.client.emit("audio_chunk", payload)
            log.info(
                "[%s] Submitted request %d/5 | chunk_id=%s",
                self.name,
                request_number,
                chunk_id,
            )
        except Exception as exc:
            self.state.record_send_error(
                self.name, chunk_id, f"{type(exc).__name__}: {exc}"
            )
            log.exception(
                "[%s] Could not emit chunk %s", self.name, chunk_id
            )

        return chunk_id

    def disconnect(self) -> None:
        try:
            if self.client.connected:
                self.client.disconnect()
        except Exception:
            log.exception("[%s] Error during disconnect", self.name)


# ---------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------

def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent)
    return round(ordered[index], 3)


def build_report(
    state_snapshot: dict[str, Any],
    started_at: str,
    finished_at: str,
    users: int,
    requests_per_user: int,
    server_url: str,
    room_id: str,
    audio_path: str,
    languages: list[str],
) -> dict[str, Any]:
    expected = state_snapshot["expected_chunk_ids"]
    sent_at = state_snapshot["sent_at"]
    terminal = state_snapshot["terminal"]

    latencies_ms: list[float] = []
    successful = 0
    failed = 0
    timed_out_or_missing: list[str] = []

    per_request: list[dict[str, Any]] = []

    for chunk_id in expected:
        outcome = terminal.get(chunk_id)
        sent = sent_at.get(chunk_id)

        latency = None
        if sent is not None and outcome:
            received_monotonic = outcome.get("received_monotonic")
            if received_monotonic is not None:
                latency = round((received_monotonic - sent) * 1000, 3)
                latencies_ms.append(latency)

        if outcome is None:
            timed_out_or_missing.append(chunk_id)
            status = "no_terminal_event"
            error = None
        elif outcome["event"] == "chunk_complete":
            status = outcome.get("status") or "completed"
            error = None
            successful += 1
        else:
            status = outcome.get("status") or "failed"
            error = outcome.get("error")
            failed += 1

        per_request.append({
            "chunk_id": chunk_id,
            "user": state_snapshot["sent_by"].get(chunk_id),
            "status": status,
            "terminal_event": outcome.get("event") if outcome else None,
            "error": error,
            "received_by": outcome.get("received_by") if outcome else None,
            "client_observed_latency_ms": latency,
        })

    total_expected = users * requests_per_user
    total_terminal = len(terminal)
    total_seconds = None

    try:
        start_dt = datetime.fromisoformat(started_at)
        end_dt = datetime.fromisoformat(finished_at)
        total_seconds = round((end_dt - start_dt).total_seconds(), 3)
    except Exception:
        pass

    return {
        "test": {
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": total_seconds,
            "server_url": server_url,
            "room_id": room_id,
            "audio_file": audio_path,
            "virtual_users": users,
            "requests_per_user": requests_per_user,
            "expected_requests": total_expected,
            "submitted_requests": len(expected),
            "terminal_events_received": total_terminal,
            "successful_terminal_events": successful,
            "failed_terminal_events": failed,
            "missing_terminal_events": timed_out_or_missing,
            "client_latency_ms": {
                "count": len(latencies_ms),
                "mean": round(statistics.mean(latencies_ms), 3)
                if latencies_ms else None,
                "median": round(statistics.median(latencies_ms), 3)
                if latencies_ms else None,
                "min": round(min(latencies_ms), 3)
                if latencies_ms else None,
                "max": round(max(latencies_ms), 3)
                if latencies_ms else None,
                "p95": percentile(latencies_ms, 0.95),
            },
            "target_languages_assigned": languages,
        },
        "socket_events": state_snapshot["event_counts"],
        "registrations": state_snapshot["registration_results"],
        "send_errors": state_snapshot["send_errors"],
        "requests": per_request,
        "notes": [
            "A chunk_complete event means the sender received the server's "
            "final completion event; inspect its status field for pipeline "
            "outcomes such as completed, no_speech, or tts_failed.",
            "chunk_result and translated_chunk are delivery events and can "
            "occur multiple times per request because results are routed to "
            "room participants.",
            "Use the server-side test_results.txt for queue wait, ASR, "
            "OpenRouter, TTS, delivery, and end-to-end stage analytics.",
        ],
    }


# ---------------------------------------------------------------------
# Main test runner
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate multiple Socket.IO participants and audio requests."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("TEST_SERVER_URL", "http://127.0.0.1:5000"),
        help="Running Flask-SocketIO server URL.",
    )
    parser.add_argument(
        "--audio",
        default="input.wav",
        help="Path to the test WAV file (default: input.wav).",
    )
    parser.add_argument(
        "--room",
        default="main_room",
        help="Room in which all virtual users will register.",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=10,
        help="Number of virtual users (default: 10).",
    )
    parser.add_argument(
        "--requests-per-user",
        type=int,
        default=5,
        help="Audio requests sent by each user (default: 5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Maximum seconds to wait for all terminal events (default: 600).",
    )
    parser.add_argument(
        "--registration-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for each registration response.",
    )
    parser.add_argument(
        "--send-stagger",
        type=float,
        default=0.0,
        help="Optional delay in seconds between requests from the same user.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional JSON report path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.users < 1 or args.requests_per_user < 1:
        log.error("--users and --requests-per-user must both be >= 1.")
        return 2

    audio_file = Path(args.audio)
    if not audio_file.is_file():
        log.error(
            "Audio file not found: %s. Place input.wav beside full_test.py "
            "or pass --audio with its path.",
            audio_file,
        )
        return 2

    # Read the audio once and reuse its base64 representation for all users.
    audio_bytes = audio_file.read_bytes()
    if not audio_bytes:
        log.error("Audio file is empty: %s", audio_file)
        return 2

    audio_base64 = base64.b64encode(audio_bytes).decode("ascii")

    # Use the exact language codes accepted by the server.
    supported_languages = list(getattr(Config, "LANGUAGES", {}).keys())
    if not supported_languages:
        log.error(
            "Config.LANGUAGES is empty or unavailable in pipeline.py. "
            "The test needs at least one supported language code."
        )
        return 2

    languages = [
        supported_languages[i % len(supported_languages)]
        for i in range(args.users)
    ]

    run_id = uuid.uuid4().hex[:8]
    state = TestState()
    participants: list[VirtualParticipant] = []

    log.info("=" * 72)
    log.info("MULTI-USER SOCKET.IO LOAD TEST")
    log.info("Server: %s", args.url)
    log.info("Room: %s", args.room)
    log.info("Users: %d", args.users)
    log.info("Requests per user: %d", args.requests_per_user)
    log.info("Total requests: %d", args.users * args.requests_per_user)
    log.info("Audio: %s (%d bytes)", audio_file, len(audio_bytes))
    log.info("Supported languages: %s", supported_languages)
    log.info("Assigned languages: %s", languages)
    log.info("Run ID: %s", run_id)
    log.info("=" * 72)

    started_at = datetime.now(timezone.utc).isoformat()
    test_start = time.monotonic()
    all_registered = False

    try:
        # -------------------------------------------------------------
        # Phase 1: Connect and register all participants.
        # Sequential registration makes room membership deterministic;
        # all clients remain connected during the actual concurrent load.
        # -------------------------------------------------------------
        log.info("PHASE 1/3: Connecting and registering users...")

        for index in range(args.users):
            participant = VirtualParticipant(
                user_number=index + 1,
                server_url=args.url,
                room_id=args.room,
                target_language=languages[index],
                state=state,
            )
            participants.append(participant)

            participant.connect_and_register(
                timeout_s=args.registration_timeout
            )

        all_registered = True
        log.info(
            "All %d participants registered successfully.",
            len(participants),
        )

        # Give the server a moment to finish broadcasting room status after
        # the final registration, so the first request sees all participants.
        time.sleep(0.5)

        # -------------------------------------------------------------
        # Phase 2: Each participant sends its requests.
        # One sender thread per participant creates concurrent traffic
        # across the 10 independent Socket.IO connections.
        # -------------------------------------------------------------
        log.info("PHASE 2/3: Sending audio requests concurrently...")

        def send_for_participant(
            participant: VirtualParticipant,
        ) -> list[str]:
            chunk_ids: list[str] = []
            for request_number in range(1, args.requests_per_user + 1):
                chunk_id = participant.send_audio_request(
                    audio_base64=audio_base64,
                    request_number=request_number,
                    run_id=run_id,
                )
                chunk_ids.append(chunk_id)

                if args.send_stagger > 0 and request_number < args.requests_per_user:
                    time.sleep(args.send_stagger)

            return chunk_ids

        with ThreadPoolExecutor(
            max_workers=min(args.users, 32),
            thread_name_prefix="load-user",
        ) as executor:
            futures = [
                executor.submit(send_for_participant, participant)
                for participant in participants
            ]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    log.exception("A participant send task failed.")

        expected_count = args.users * args.requests_per_user

        log.info(
            "All send loops finished. Waiting for %d terminal events "
            "(timeout: %.1f seconds)...",
            expected_count,
            args.timeout,
        )

        # -------------------------------------------------------------
        # Phase 3: Wait for each submitted request to finish or fail.
        # -------------------------------------------------------------
        log.info("PHASE 3/3: Collecting results...")
        all_finished = state.wait_for_all(
            expected_count=expected_count,
            timeout_s=args.timeout,
        )

        finished_at = datetime.now(timezone.utc).isoformat()
        elapsed = time.monotonic() - test_start

        snapshot = state.snapshot()
        terminal_count = len(snapshot["terminal"])
        missing_count = max(0, expected_count - terminal_count)

        log.info("-" * 72)
        log.info("TEST FINISHED")
        log.info("Expected requests: %d", expected_count)
        log.info("Terminal events: %d", terminal_count)
        log.info("Missing terminal events: %d", missing_count)
        log.info("Elapsed wall time: %.3f seconds", elapsed)
        log.info("Socket event counts: %s", snapshot["event_counts"])
        log.info("-" * 72)

        report = build_report(
            state_snapshot=snapshot,
            started_at=started_at,
            finished_at=finished_at,
            users=args.users,
            requests_per_user=args.requests_per_user,
            server_url=args.url,
            room_id=args.room,
            audio_path=str(audio_file.resolve()),
            languages=languages,
        )

        report["test"]["all_requests_reached_terminal_event"] = all_finished
        report["test"]["wall_time_seconds"] = round(elapsed, 3)

        report_path = (
            Path(args.report)
            if args.report
            else Path(
                f"full_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
        )
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        log.info("JSON report saved to: %s", report_path.resolve())

        # Concise per-request outcome listing.
        for request_result in report["requests"]:
            log.info(
                "%-34s | %-22s | %s",
                request_result["chunk_id"],
                request_result["status"],
                request_result["terminal_event"] or "NO EVENT",
            )

        return 0 if all_finished and not snapshot["send_errors"] else 1

    except KeyboardInterrupt:
        log.warning("Test interrupted by user.")
        return 130

    except Exception as exc:
        log.exception("Load test failed: %s", exc)
        return 1

    finally:
        # Disconnect only after collecting results, so clients remain
        # available to receive all room-routed translation events.
        for participant in participants:
            participant.disconnect()

        if not all_registered:
            log.warning(
                "The test did not reach the load phase because one or more "
                "participants could not register."
            )


if __name__ == "__main__":
    raise SystemExit(main())
