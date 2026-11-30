import base64
import binascii
import logging
import os
import time
import uuid

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit, join_room

from job_manager import AudioJob, JobManager, QueueFullError
from pipeline import (
    Config,
    InputData,
    LanguageResult,
    Model,
    NoSpeechError,
    PreCompute,
)
from room import RoomManager


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

socketio = SocketIO(
    app,
    async_mode="threading",
    cors_allowed_origins=None,
    max_http_buffer_size=2 * 1024 * 1024,
)

MAIN_ROOM = "main_room"

JOB_WORKERS = int(os.getenv("JOB_WORKERS", "4"))
JOB_QUEUE_MAX = int(os.getenv("JOB_QUEUE_MAX", "32"))
JOB_MAX_WAIT_S = float(os.getenv("JOB_MAX_WAIT_S", "6"))

room_manager = RoomManager(default_room=MAIN_ROOM)

precompute = PreCompute()
precompute.run()
model = Model(precompute)


# ============================================================
# HELPERS
# ============================================================

def encode_audio(audio_bytes):
    return base64.b64encode(audio_bytes).decode("utf-8")


def is_ajax_request():
    return (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.accept_mimetypes.best == "application/json"
    )


def validate_audio_filename(filename):
    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[-1].lower()
    return extension in {"wav", "mp3", "m4a", "ogg", "flac", "webm", "aac"}


def broadcast_room_status(room_id):
    participants = room_manager.get_room_participants(room_id)
    languages = room_manager.get_required_languages(room_id)

    socketio.emit(
        "room_status",
        {
            "connected": True,
            "room": room_id,
            "participant_count": len(participants),
            "required_languages": languages,
            "participants": [
                {
                    "name": p["name"],
                    "target_language": p["target_language"],
                }
                for p in participants
            ],
        },
        to=room_id,
    )


def process_audio(audio_bytes, target_languages):
    """Synchronous helper used by the HTTP upload route."""

    if not audio_bytes:
        raise ValueError("Audio data is empty.")

    if not target_languages:
        raise ValueError("No registered participants require translation.")

    output = model.run(
        InputData(audio=audio_bytes, target_languages=target_languages)
    )

    return {
        "transcript": output.transcript,
        "translations": output.translations,
        "audio_by_language": output.output_audio_by_language,
    }


# ============================================================
# JOB PROCESSING (runs on worker threads)
# ============================================================

def _base_payload(job: AudioJob) -> dict:
    meta = job.metadata
    return {
        "job_id": job.job_id,
        "sender_id": meta["sender_sid"],
        "participant_name": meta["participant_name"],
        "room_id": meta["room_id"],
        "chunk_id": meta["chunk_id"],
        "chunk_number": meta["chunk_number"],
        "sequence_number": meta["sequence_number"],
        "captured_at": meta["captured_at"],
        "elapsed_ms": meta["elapsed_ms"],
    }


def _deliver_language(job: AudioJob, transcript: str, result: LanguageResult):
    """Called the moment ONE language finishes TTS."""

    recipients = job.recipients.get(result.language, [])
    base = _base_payload(job)
    sender_sid = job.metadata["sender_sid"]

    failed = result.status != "ok"

    # A TTS failure must not hide the translation: send the text with
    # no audio and the reason.
    payload = {
        **base,
        "target_language": result.language,
        "transcript": transcript,
        "translated_text": result.text,
        "audio_base64": None if failed else encode_audio(result.audio),
        "tts_error": result.error if failed else None,
    }

    for sid in recipients:
        if sid == sender_sid:
            socketio.emit(
                "chunk_result", {"success": True, **payload}, to=sid
            )
        else:
            socketio.emit("translated_chunk", payload, to=sid)


def process_job(job: AudioJob, queue_wait_ms: float) -> str:
    sender_sid = job.metadata["sender_sid"]
    base = _base_payload(job)

    def on_language_ready(transcript, result):
        _deliver_language(job, transcript, result)

    try:
        output = model.run(
            InputData(audio=job.audio, target_languages=job.target_languages),
            on_language_ready=on_language_ready,
        )
    except NoSpeechError:
        socketio.emit(
            "chunk_complete",
            {**base, "status": "no_speech", "queue_wait_ms": round(queue_wait_ms, 3)},
            to=sender_sid,
        )
        return "no_speech"
    except Exception as exc:
        app.logger.exception("Job %s failed.", job.job_id)
        error = (
            str(exc) if isinstance(exc, ValueError)
            else "Audio processing failed. Check server logs."
        )
        # Tell every subscriber, not only the sender.
        for sids in job.recipients.values():
            for sid in sids:
                socketio.emit("chunk_error", {**base, "error": error}, to=sid)
        return "failed"

    timings = dict(output.timings_ms)
    timings["queue_wait_ms"] = round(queue_wait_ms, 3)

    socketio.emit(
        "chunk_complete",
        {
            **base,
            "status": output.status,
            "transcript": output.transcript,
            "languages": {
                code: {
                    "status": result.status,
                    "error": result.error,
                    "tts_ms": result.tts_ms,
                }
                for code, result in output.language_results.items()
            },
            "timings_ms": timings,
            "api_metrics": output.api_metrics,
            "since_received_ms": round(
                (time.perf_counter() - job.received_at) * 1000, 3
            ),
        },
        to=sender_sid,
    )

    return "failed" if output.status == "tts_failed" else "completed"


def handle_expired(job: AudioJob, queue_wait_ms: float):
    base = _base_payload(job)
    socketio.emit(
        "chunk_error",
        {
            **base,
            "error": "Chunk expired in queue (server overloaded).",
            "queue_wait_ms": round(queue_wait_ms, 3),
        },
        to=job.metadata["sender_sid"],
    )


job_manager = JobManager(
    handler=process_job,
    on_expired=handle_expired,
    workers=JOB_WORKERS,
    max_queue=JOB_QUEUE_MAX,
    max_wait_s=JOB_MAX_WAIT_S,
)
job_manager.start()


# ============================================================
# HTTP
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    audio_file = request.files.get("audio")
    target_language = request.form.get("target_language", "te").strip().lower()

    def fail(message, code):
        if is_ajax_request():
            return jsonify({"error": message}), code
        return render_template("index.html", error=message), code

    if not audio_file or not audio_file.filename:
        return fail("Please select an audio file.", 400)

    if not validate_audio_filename(audio_file.filename):
        return fail("Unsupported audio format.", 400)

    if target_language not in Config.LANGUAGES:
        return fail("Unsupported target language.", 400)

    try:
        audio_bytes = audio_file.read()

        if not audio_bytes:
            raise ValueError("The uploaded audio file is empty.")

        result = process_audio(audio_bytes, [target_language])

        response_data = {
            "success": True,
            "transcript": result["transcript"],
            "translated_text": result["translations"][target_language],
            "audio_base64": encode_audio(
                result["audio_by_language"][target_language]
            ),
            "target_language": target_language,
        }

        if is_ajax_request():
            return jsonify(response_data)

        return render_template(
            "index.html",
            filename=audio_file.filename,
            transcript=response_data["transcript"],
            translated_text=response_data["translated_text"],
            audio_base64=response_data["audio_base64"],
            target_language=target_language,
        )

    except NoSpeechError:
        return fail("No speech was recognized in the audio.", 422)
    except Exception:
        app.logger.exception("Audio upload processing failed.")
        return fail("Audio processing failed. Check the server logs.", 500)


@app.route("/stats")
def stats():
    """Live job counters; used by load tests and the dashboard."""

    return jsonify(job_manager.stats())


# ============================================================
# SOCKET EVENTS
# ============================================================

@socketio.on("connect")
def handle_connect(auth=None):
    app.logger.info("Socket connected: %s", request.sid)

    emit(
        "room_status",
        {
            "connected": True,
            "registered": False,
            "message": "Connected. Please register to join the room.",
        },
    )


@socketio.on("register")
def handle_register(data):
    if not isinstance(data, dict):
        emit(
            "registration_result",
            {"success": False, "error": "Registration data must be an object."},
        )
        return

    name = data.get("name")
    target_language = data.get("target_language")
    room_id = data.get("room_id", MAIN_ROOM)

    if not isinstance(target_language, str):
        emit(
            "registration_result",
            {"success": False, "error": "A valid target language is required."},
        )
        return

    target_language = target_language.strip().lower()

    if target_language not in Config.LANGUAGES:
        emit(
            "registration_result",
            {
                "success": False,
                "error": f"Unsupported target language: {target_language}",
            },
        )
        return

    try:
        participant = room_manager.register(
            socket_id=request.sid,
            name=name,
            target_language=target_language,
            room_id=room_id,
        )

        join_room(participant["room_id"])

        emit(
            "registration_result",
            {
                "success": True,
                "registered": True,
                "socket_id": participant["socket_id"],
                "name": participant["name"],
                "target_language": participant["target_language"],
                "room_id": participant["room_id"],
                "required_languages": room_manager.get_required_languages(
                    participant["room_id"]
                ),
                "participant_count": room_manager.participant_count(
                    participant["room_id"]
                ),
            },
        )

        broadcast_room_status(participant["room_id"])

    except (TypeError, ValueError) as exc:
        emit("registration_result", {"success": False, "error": str(exc)})


@socketio.on("audio_chunk")
def handle_audio_chunk(data):
    """
    Accept a chunk and queue it. Returns immediately; results are
    pushed later from worker threads.

    Payload (new fields are optional, old clients keep working):
        {
            "room_id": "main_room",
            "audio_base64": "...",
            "chunk_number": 1,
            "chunk_id": "USER_A_000001",
            "sequence_number": 1,
            "captured_at": "...",
            "elapsed_ms": 2000
        }
    """

    sender_sid = request.sid

    if not isinstance(data, dict):
        emit("chunk_error", {"error": "Audio chunk payload must be an object."})
        return

    participant = room_manager.get_participant(sender_sid)

    if participant is None:
        emit("chunk_error", {"error": "Register before sending audio."})
        return

    room_id = data.get("room_id", participant["room_id"])

    if not isinstance(room_id, str) or not room_id.strip():
        emit("chunk_error", {"error": "A valid room ID is required."})
        return

    if room_id.strip() != participant["room_id"]:
        emit("chunk_error", {"error": "You are not registered in this room."})
        return

    room_id = participant["room_id"]

    chunk_number = data.get("chunk_number", 0)
    sequence_number = data.get("sequence_number", chunk_number)
    chunk_id = data.get("chunk_id") or f"{sender_sid}_{chunk_number}"
    captured_at = data.get("captured_at")
    elapsed_ms = data.get("elapsed_ms", 0)

    if not isinstance(chunk_id, str) or len(chunk_id) > 128:
        emit("chunk_error", {"chunk_number": chunk_number, "error": "Invalid chunk_id."})
        return

    audio_base64 = data.get("audio_base64")

    if not isinstance(audio_base64, str) or not audio_base64:
        emit(
            "chunk_error",
            {"chunk_number": chunk_number, "chunk_id": chunk_id,
             "error": "No audio data received."},
        )
        return

    try:
        audio_bytes = base64.b64decode(audio_base64, validate=True)

        if not audio_bytes:
            raise ValueError("The audio chunk is empty.")

        # ONE consistent snapshot of the room at acceptance time:
        # which languages are needed and who receives each of them.
        recipients: dict[str, list[str]] = {}
        for p in room_manager.get_room_participants(room_id):
            recipients.setdefault(p["target_language"], []).append(
                p["socket_id"]
            )

        if not recipients:
            raise ValueError("No registered participants require translation.")

        job = AudioJob(
            job_id=uuid.uuid4().hex[:12],
            audio=audio_bytes,
            metadata={
                "sender_sid": sender_sid,
                "participant_name": participant["name"],
                "room_id": room_id,
                "chunk_id": chunk_id,
                "chunk_number": chunk_number,
                "sequence_number": sequence_number,
                "captured_at": captured_at,
                "elapsed_ms": elapsed_ms,
                "source_language": Config.SOURCE_LANGUAGE,
            },
            target_languages=sorted(recipients),
            recipients=recipients,
        )

        job_manager.submit(job)

    except QueueFullError as exc:
        emit(
            "chunk_error",
            {"chunk_number": chunk_number, "chunk_id": chunk_id,
             "captured_at": captured_at, "error": str(exc)},
        )
    except (binascii.Error, ValueError) as exc:
        emit(
            "chunk_error",
            {"chunk_number": chunk_number, "chunk_id": chunk_id,
             "captured_at": captured_at, "error": str(exc)},
        )
    except Exception:
        app.logger.exception("Could not accept chunk from %s", sender_sid)
        emit(
            "chunk_error",
            {"chunk_number": chunk_number, "chunk_id": chunk_id,
             "captured_at": captured_at,
             "error": "Could not accept audio chunk."},
        )


@socketio.on("disconnect")
def handle_disconnect(reason=None):
    participant = room_manager.unregister(request.sid)

    if participant is None:
        return

    broadcast_room_status(participant["room_id"])


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    socketio.run(
        app,
        host="0.0.0.0",
        port=5000,
        # The Werkzeug reloader would start a second process and load
        # every Whisper instance twice, so it is disabled.
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )
