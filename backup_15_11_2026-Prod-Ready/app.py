
import base64
import binascii
import json
import logging
import os
import time
import uuid
from datetime import datetime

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

from tracer import trace


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)



def elapsed_ms(start):
    """Calculate elapsed time using a monotonic clock."""
    return round((time.perf_counter() - start) * 1000, 3)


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

trace(
    "APPLICATION_INITIALIZED",
    main_room=MAIN_ROOM,
    job_workers=JOB_WORKERS,
    job_queue_max=JOB_QUEUE_MAX,
    job_max_wait_s=JOB_MAX_WAIT_S,
    whisper_instances=Config.WHISPER_INSTANCES,
    whisper_model=Config.WHISPER_MODEL,
    openrouter_model=Config.OPENROUTER_MODEL,
)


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
    start = time.perf_counter()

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

    trace(
        "ROOM_STATUS_BROADCAST",
        room_id=room_id,
        participant_count=len(participants),
        required_languages=languages,
        duration_ms=elapsed_ms(start),
    )


def process_audio(audio_bytes, target_languages):
    """Synchronous helper used by the HTTP upload route."""

    start = time.perf_counter()

    if not audio_bytes:
        raise ValueError("Audio data is empty.")

    if not target_languages:
        raise ValueError("No registered participants require translation.")

    trace(
        "HTTP_PIPELINE_STARTED",
        target_languages=target_languages,
        audio_size_bytes=len(audio_bytes),
    )

    output = model.run(
        InputData(audio=audio_bytes, target_languages=target_languages)
    )

    trace(
        "HTTP_PIPELINE_COMPLETED",
        status=output.status,
        transcript_length=len(output.transcript),
        languages=list(output.language_results.keys()),
        timings_ms=output.timings_ms,
        total_duration_ms=elapsed_ms(start),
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

    delivery_start = time.perf_counter()

    recipients = job.recipients.get(result.language, [])
    base = _base_payload(job)
    sender_sid = job.metadata["sender_sid"]

    room_id = job.metadata["room_id"]
    chunk_id = job.metadata["chunk_id"]
    job_id = job.job_id

    failed = result.status != "ok"

    trace(
        "LANGUAGE_DELIVERY_STARTED",
        room_id=room_id,
        sender=job.metadata["participant_name"],
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job_id,
        language=result.language,
        tts_status=result.status,
        tts_duration_ms=result.tts_ms,
        audio_size_bytes=len(result.audio) if result.audio else 0,
        recipient_count=len(recipients),
        recipients=recipients,
    )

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

    encoding_duration = elapsed_ms(delivery_start)

    trace(
        "LANGUAGE_PAYLOAD_PREPARED",
        room_id=room_id,
        sender=job.metadata["participant_name"],
        chunk_id=chunk_id,
        job_id=job_id,
        language=result.language,
        status=result.status,
        encoding_duration_ms=encoding_duration,
        payload_audio_size_bytes=(
            len(payload["audio_base64"])
            if payload["audio_base64"] else 0
        ),
    )

    emission_start = time.perf_counter()

    for sid in recipients:
        emit_start = time.perf_counter()

        if sid == sender_sid:
            socketio.emit(
                "chunk_result", {"success": True, **payload}, to=sid
            )
            event_name = "chunk_result"
        else:
            socketio.emit("translated_chunk", payload, to=sid)
            event_name = "translated_chunk"

        trace(
            "SOCKET_LANGUAGE_EMITTED",
            room_id=room_id,
            sender=job.metadata["participant_name"],
            sender_id=sender_sid,
            recipient_id=sid,
            chunk_id=chunk_id,
            job_id=job_id,
            language=result.language,
            socket_event=event_name,
            emit_call_duration_ms=elapsed_ms(emit_start),
        )

    trace(
        "LANGUAGE_DELIVERY_COMPLETED",
        room_id=room_id,
        sender=job.metadata["participant_name"],
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job_id,
        language=result.language,
        status=result.status,
        recipient_count=len(recipients),
        emission_duration_ms=elapsed_ms(emission_start),
        total_delivery_duration_ms=elapsed_ms(delivery_start),
    )


def process_job(job: AudioJob, queue_wait_ms: float) -> str:
    """Process one audio job on a worker thread."""

    job_start = time.perf_counter()

    sender_sid = job.metadata["sender_sid"]
    base = _base_payload(job)

    room_id = job.metadata["room_id"]
    chunk_id = job.metadata["chunk_id"]
    participant_name = job.metadata["participant_name"]

    trace(
        "JOB_PROCESSING_STARTED",
        room_id=room_id,
        sender=participant_name,
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job.job_id,
        chunk_number=job.metadata["chunk_number"],
        sequence_number=job.metadata["sequence_number"],
        captured_at=job.metadata["captured_at"],
        audio_size_bytes=len(job.audio),
        target_languages=job.target_languages,
        recipients=job.recipients,
        queue_wait_ms=round(queue_wait_ms, 3),
        worker_thread=__import__("threading").current_thread().name,
    )

    def on_language_ready(transcript, result):
        callback_start = time.perf_counter()

        trace(
            "LANGUAGE_CALLBACK_TRIGGERED",
            room_id=room_id,
            sender=participant_name,
            chunk_id=chunk_id,
            job_id=job.job_id,
            language=result.language,
            tts_status=result.status,
            tts_duration_ms=result.tts_ms,
        )

        _deliver_language(job, transcript, result)

        trace(
            "LANGUAGE_CALLBACK_COMPLETED",
            room_id=room_id,
            sender=participant_name,
            chunk_id=chunk_id,
            job_id=job.job_id,
            language=result.language,
            callback_duration_ms=elapsed_ms(callback_start),
        )

    try:
        pipeline_start = time.perf_counter()

        trace(
            "PIPELINE_EXECUTION_STARTED",
            room_id=room_id,
            sender=participant_name,
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            target_languages=job.target_languages,
        )

        output = model.run(
            InputData(audio=job.audio, target_languages=job.target_languages),
            on_language_ready=on_language_ready,
        )

        pipeline_duration = elapsed_ms(pipeline_start)

        trace(
            "PIPELINE_EXECUTION_COMPLETED",
            room_id=room_id,
            sender=participant_name,
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            status=output.status,
            transcript_length=len(output.transcript),
            transcript=output.transcript,
            requested_languages=job.target_languages,
            successful_languages=list(output.output_audio_by_language.keys()),
            language_results={
                code: {
                    "status": result.status,
                    "tts_ms": result.tts_ms,
                    "audio_size_bytes": (
                        len(result.audio) if result.audio else 0
                    ),
                    "error": result.error,
                }
                for code, result in output.language_results.items()
            },
            stage_timings_ms=output.timings_ms,
            api_metrics=output.api_metrics,
            pipeline_duration_ms=pipeline_duration,
        )

    except NoSpeechError:
        trace(
            "JOB_NO_SPEECH",
            room_id=room_id,
            sender=participant_name,
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            queue_wait_ms=round(queue_wait_ms, 3),
            job_duration_ms=elapsed_ms(job_start),
        )

        emit_start = time.perf_counter()

        socketio.emit(
            "chunk_complete",
            {
                **base,
                "status": "no_speech",
                "queue_wait_ms": round(queue_wait_ms, 3),
            },
            to=sender_sid,
        )

        trace(
            "NO_SPEECH_EVENT_EMITTED",
            room_id=room_id,
            sender=participant_name,
            chunk_id=chunk_id,
            job_id=job.job_id,
            emit_duration_ms=elapsed_ms(emit_start),
        )

        return "no_speech"

    except Exception as exc:
        trace(
            "JOB_PROCESSING_FAILED",
            room_id=room_id,
            sender=participant_name,
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            error_type=type(exc).__name__,
            error=str(exc),
            job_duration_ms=elapsed_ms(job_start),
        )

        app.logger.exception("Job %s failed.", job.job_id)

        error = (
            str(exc) if isinstance(exc, ValueError)
            else "Audio processing failed. Check server logs."
        )

        emission_start = time.perf_counter()

        # Tell every subscriber, not only the sender.
        for sids in job.recipients.values():
            for sid in sids:
                socketio.emit(
                    "chunk_error",
                    {**base, "error": error},
                    to=sid,
                )

        trace(
            "JOB_ERROR_NOTIFICATIONS_COMPLETED",
            room_id=room_id,
            sender=participant_name,
            chunk_id=chunk_id,
            job_id=job.job_id,
            notification_duration_ms=elapsed_ms(emission_start),
            total_job_duration_ms=elapsed_ms(job_start),
        )

        return "failed"

    # --------------------------------------------------------
    # PIPELINE TIMING SUMMARY
    # --------------------------------------------------------

    timings = dict(output.timings_ms)
    timings["queue_wait_ms"] = round(queue_wait_ms, 3)
    timings["app_pipeline_duration_ms"] = pipeline_duration
    timings["total_job_duration_ms"] = elapsed_ms(job_start)

    trace(
        "JOB_TIMING_SUMMARY",
        room_id=room_id,
        sender=participant_name,
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job.job_id,
        chunk_number=job.metadata["chunk_number"],
        sequence_number=job.metadata["sequence_number"],
        captured_at=job.metadata["captured_at"],
        queue_wait_ms=round(queue_wait_ms, 3),
        stage_timings_ms=timings,
        api_metrics=output.api_metrics,
        status=output.status,
    )

    # --------------------------------------------------------
    # SEND FINAL COMPLETION EVENT
    # --------------------------------------------------------

    completion_start = time.perf_counter()

    since_received_ms = round(
        (time.perf_counter() - job.received_at) * 1000, 3
    )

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
            "since_received_ms": since_received_ms,
        },
        to=sender_sid,
    )

    completion_emit_duration = elapsed_ms(completion_start)

    trace(
        "CHUNK_COMPLETE_EVENT_EMITTED",
        room_id=room_id,
        sender=participant_name,
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job.job_id,
        status=output.status,
        emit_duration_ms=completion_emit_duration,
        since_received_ms=since_received_ms,
    )

    final_status = (
        "failed" if output.status == "tts_failed" else "completed"
    )

    trace(
        "JOB_PROCESSING_FINISHED",
        room_id=room_id,
        sender=participant_name,
        sender_id=sender_sid,
        chunk_id=chunk_id,
        job_id=job.job_id,
        status=final_status,
        pipeline_status=output.status,
        queue_wait_ms=round(queue_wait_ms, 3),
        pipeline_duration_ms=pipeline_duration,
        total_job_duration_ms=elapsed_ms(job_start),
        since_received_ms=round(
            (time.perf_counter() - job.received_at) * 1000, 3
        ),
        successful_languages=list(output.output_audio_by_language.keys()),
        total_languages=len(output.language_results),
    )

    return final_status


def handle_expired(job: AudioJob, queue_wait_ms: float):
    base = _base_payload(job)

    trace(
        "JOB_EXPIRED",
        room_id=job.metadata["room_id"],
        sender=job.metadata["participant_name"],
        sender_id=job.metadata["sender_sid"],
        chunk_id=job.metadata["chunk_id"],
        job_id=job.job_id,
        chunk_number=job.metadata["chunk_number"],
        queue_wait_ms=round(queue_wait_ms, 3),
        audio_size_bytes=len(job.audio),
        target_languages=job.target_languages,
        reason="Chunk exceeded maximum queue waiting time.",
    )

    emit_start = time.perf_counter()

    socketio.emit(
        "chunk_error",
        {
            **base,
            "error": "Chunk expired in queue (server overloaded).",
            "queue_wait_ms": round(queue_wait_ms, 3),
        },
        to=job.metadata["sender_sid"],
    )

    trace(
        "EXPIRED_CHUNK_NOTIFICATION_EMITTED",
        room_id=job.metadata["room_id"],
        sender=job.metadata["participant_name"],
        chunk_id=job.metadata["chunk_id"],
        job_id=job.job_id,
        emit_duration_ms=elapsed_ms(emit_start),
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
    request_start = time.perf_counter()

    if request.method == "GET":
        return render_template("index.html")

    audio_file = request.files.get("audio")
    target_language = request.form.get("target_language", "te").strip().lower()

    def fail(message, code):
        trace(
            "HTTP_UPLOAD_FAILED",
            target_language=target_language,
            error=message,
            http_status=code,
            total_duration_ms=elapsed_ms(request_start),
        )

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
        read_start = time.perf_counter()

        audio_bytes = audio_file.read()

        trace(
            "HTTP_AUDIO_READ",
            filename=audio_file.filename,
            target_language=target_language,
            audio_size_bytes=len(audio_bytes),
            duration_ms=elapsed_ms(read_start),
        )

        if not audio_bytes:
            raise ValueError("The uploaded audio file is empty.")

        result = process_audio(audio_bytes, [target_language])

        response_start = time.perf_counter()

        response_data = {
            "success": True,
            "transcript": result["transcript"],
            "translated_text": result["translations"][target_language],
            "audio_base64": encode_audio(
                result["audio_by_language"][target_language]
            ),
            "target_language": target_language,
        }

        trace(
            "HTTP_RESPONSE_PREPARED",
            target_language=target_language,
            audio_size_bytes=len(result["audio_by_language"][target_language]),
            response_preparation_ms=elapsed_ms(response_start),
            total_request_duration_ms=elapsed_ms(request_start),
        )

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

    except Exception as exc:
        trace(
            "HTTP_UPLOAD_EXCEPTION",
            error_type=type(exc).__name__,
            error=str(exc),
            total_duration_ms=elapsed_ms(request_start),
        )

        app.logger.exception("Audio upload processing failed.")
        return fail(
            "Audio processing failed. Check the server logs.", 500
        )


@app.route("/stats")
def stats():
    """Live job counters; used by load tests and the dashboard."""

    start = time.perf_counter()

    result = job_manager.stats()

    trace(
        "JOB_MANAGER_STATS",
        stats=result,
        response_generation_ms=elapsed_ms(start),
    )

    return jsonify(result)


# ============================================================
# SOCKET EVENTS
# ============================================================

@socketio.on("connect")
def handle_connect(auth=None):
    start = time.perf_counter()

    sender_sid = request.sid

    app.logger.info("Socket connected: %s", sender_sid)

    trace(
        "SOCKET_CONNECTED",
        sender_id=sender_sid,
    )

    emit(
        "room_status",
        {
            "connected": True,
            "registered": False,
            "message": "Connected. Please register to join the room.",
        },
    )

    trace(
        "INITIAL_ROOM_STATUS_EMITTED",
        sender_id=sender_sid,
        duration_ms=elapsed_ms(start),
    )


@socketio.on("register")
def handle_register(data):
    start = time.perf_counter()

    sender_sid = request.sid

    if not isinstance(data, dict):
        trace(
            "REGISTRATION_FAILED",
            sender_id=sender_sid,
            reason="Registration data must be an object.",
        )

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
        registration_start = time.perf_counter()

        participant = room_manager.register(
            socket_id=sender_sid,
            name=name,
            target_language=target_language,
            room_id=room_id,
        )

        registration_duration = elapsed_ms(registration_start)

        join_start = time.perf_counter()

        join_room(participant["room_id"])

        join_duration = elapsed_ms(join_start)

        required_languages = room_manager.get_required_languages(
            participant["room_id"]
        )

        participant_count = room_manager.participant_count(
            participant["room_id"]
        )

        emit_start = time.perf_counter()

        emit(
            "registration_result",
            {
                "success": True,
                "registered": True,
                "socket_id": participant["socket_id"],
                "name": participant["name"],
                "target_language": participant["target_language"],
                "room_id": participant["room_id"],
                "required_languages": required_languages,
                "participant_count": participant_count,
            },
        )

        registration_emit_duration = elapsed_ms(emit_start)

        trace(
            "PARTICIPANT_REGISTERED",
            room_id=participant["room_id"],
            sender=participant["name"],
            sender_id=sender_sid,
            target_language=participant["target_language"],
            participant_count=participant_count,
            required_languages=required_languages,
            registration_duration_ms=registration_duration,
            join_room_duration_ms=join_duration,
            registration_emit_duration_ms=registration_emit_duration,
            total_registration_duration_ms=elapsed_ms(start),
        )

        broadcast_room_status(participant["room_id"])

    except (TypeError, ValueError) as exc:
        trace(
            "REGISTRATION_FAILED",
            sender_id=sender_sid,
            room_id=room_id,
            target_language=target_language,
            error=str(exc),
            total_duration_ms=elapsed_ms(start),
        )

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

    receive_start = time.perf_counter()

    sender_sid = request.sid

    if not isinstance(data, dict):
        trace(
            "CHUNK_REJECTED",
            sender_id=sender_sid,
            reason="Audio chunk payload must be an object.",
        )

        emit("chunk_error", {"error": "Audio chunk payload must be an object."})
        return

    participant = room_manager.get_participant(sender_sid)

    if participant is None:
        trace(
            "CHUNK_REJECTED",
            sender_id=sender_sid,
            reason="Sender is not registered.",
        )

        emit("chunk_error", {"error": "Register before sending audio."})
        return

    room_id = data.get("room_id", participant["room_id"])

    if not isinstance(room_id, str) or not room_id.strip():
        trace(
            "CHUNK_REJECTED",
            sender=participant["name"],
            sender_id=sender_sid,
            reason="Invalid room ID.",
        )

        emit("chunk_error", {"error": "A valid room ID is required."})
        return

    if room_id.strip() != participant["room_id"]:
        trace(
            "CHUNK_REJECTED",
            sender=participant["name"],
            sender_id=sender_sid,
            requested_room=room_id,
            registered_room=participant["room_id"],
            reason="Participant attempted to send audio to an unregistered room.",
        )

        emit("chunk_error", {"error": "You are not registered in this room."})
        return

    room_id = participant["room_id"]

    chunk_number = data.get("chunk_number", 0)
    sequence_number = data.get("sequence_number", chunk_number)
    chunk_id = data.get("chunk_id") or f"{sender_sid}_{chunk_number}"
    captured_at = data.get("captured_at")
    elapsed = data.get("elapsed_ms", 0)

    if not isinstance(chunk_id, str) or len(chunk_id) > 128:
        trace(
            "CHUNK_REJECTED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            reason="Invalid chunk_id.",
        )

        emit(
            "chunk_error",
            {"chunk_number": chunk_number, "error": "Invalid chunk_id."},
        )
        return

    # --------------------------------------------------------
    # STEP 1: CHUNK RECEIVED
    # --------------------------------------------------------

    trace(
        "AUDIO_CHUNK_RECEIVED",
        room_id=room_id,
        sender=participant["name"],
        sender_id=sender_sid,
        chunk_id=chunk_id,
        chunk_number=chunk_number,
        sequence_number=sequence_number,
        captured_at=captured_at,
        frontend_elapsed_ms=elapsed,
        target_language=participant["target_language"],
        audio_base64_size=len(data.get("audio_base64", ""))
        if isinstance(data.get("audio_base64"), str) else 0,
    )

    audio_base64 = data.get("audio_base64")

    if not isinstance(audio_base64, str) or not audio_base64:
        trace(
            "CHUNK_REJECTED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            reason="No audio data received.",
            duration_ms=elapsed_ms(receive_start),
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "chunk_id": chunk_id,
                "error": "No audio data received.",
            },
        )
        return

    try:
        # ----------------------------------------------------
        # STEP 2: BASE64 DECODING
        # ----------------------------------------------------

        decode_start = time.perf_counter()

        audio_bytes = base64.b64decode(audio_base64, validate=True)

        decode_duration = elapsed_ms(decode_start)

        if not audio_bytes:
            raise ValueError("The audio chunk is empty.")

        trace(
            "AUDIO_BASE64_DECODED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            audio_size_bytes=len(audio_bytes),
            base64_size_bytes=len(audio_base64),
            decoding_duration_ms=decode_duration,
        )

        # ----------------------------------------------------
        # STEP 3: ROOM PARTICIPANT SNAPSHOT
        # ----------------------------------------------------

        snapshot_start = time.perf_counter()

        recipients: dict[str, list[str]] = {}

        room_participants = room_manager.get_room_participants(room_id)

        for p in room_participants:
            recipients.setdefault(p["target_language"], []).append(
                p["socket_id"]
            )

        snapshot_duration = elapsed_ms(snapshot_start)

        if not recipients:
            raise ValueError("No registered participants require translation.")

        trace(
            "ROOM_RECIPIENT_SNAPSHOT_CREATED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            participant_count=len(room_participants),
            required_languages=sorted(recipients),
            recipients=recipients,
            snapshot_duration_ms=snapshot_duration,
        )

        # ----------------------------------------------------
        # STEP 4: JOB CREATION
        # ----------------------------------------------------

        job_creation_start = time.perf_counter()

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
                "elapsed_ms": elapsed,
                "source_language": Config.SOURCE_LANGUAGE,
            },
            target_languages=sorted(recipients),
            recipients=recipients,
        )

        job_creation_duration = elapsed_ms(job_creation_start)

        trace(
            "AUDIO_JOB_CREATED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            chunk_number=chunk_number,
            sequence_number=sequence_number,
            audio_size_bytes=len(audio_bytes),
            target_languages=job.target_languages,
            recipient_count=sum(
                len(sids) for sids in recipients.values()
            ),
            job_creation_duration_ms=job_creation_duration,
        )

        # ----------------------------------------------------
        # STEP 5: JOB QUEUE SUBMISSION
        # ----------------------------------------------------

        submit_start = time.perf_counter()

        job_manager.submit(job)

        submit_duration = elapsed_ms(submit_start)

        stats = job_manager.stats()

        trace(
            "AUDIO_JOB_SUBMITTED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            job_id=job.job_id,
            target_languages=job.target_languages,
            queue_submission_duration_ms=submit_duration,
            queue_stats=stats,
            chunk_acceptance_duration_ms=elapsed_ms(receive_start),
        )

    except QueueFullError as exc:
        trace(
            "CHUNK_QUEUE_REJECTED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            chunk_number=chunk_number,
            error=str(exc),
            queue_stats=job_manager.stats(),
            total_acceptance_duration_ms=elapsed_ms(receive_start),
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "chunk_id": chunk_id,
                "captured_at": captured_at,
                "error": str(exc),
            },
        )

    except (binascii.Error, ValueError) as exc:
        trace(
            "CHUNK_PROCESSING_REJECTED",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            chunk_number=chunk_number,
            error_type=type(exc).__name__,
            error=str(exc),
            total_acceptance_duration_ms=elapsed_ms(receive_start),
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "chunk_id": chunk_id,
                "captured_at": captured_at,
                "error": str(exc),
            },
        )

    except Exception as exc:
        trace(
            "CHUNK_ACCEPTANCE_EXCEPTION",
            room_id=room_id,
            sender=participant["name"],
            sender_id=sender_sid,
            chunk_id=chunk_id,
            error_type=type(exc).__name__,
            error=str(exc),
            total_acceptance_duration_ms=elapsed_ms(receive_start),
        )

        app.logger.exception(
            "Could not accept chunk from %s", sender_sid
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "chunk_id": chunk_id,
                "captured_at": captured_at,
                "error": "Could not accept audio chunk.",
            },
        )


@socketio.on("disconnect")
def handle_disconnect(reason=None):
    start = time.perf_counter()

    sender_sid = request.sid

    participant = room_manager.unregister(sender_sid)

    if participant is None:
        trace(
            "SOCKET_DISCONNECTED_UNREGISTERED",
            sender_id=sender_sid,
            reason=reason,
            duration_ms=elapsed_ms(start),
        )
        return

    trace(
        "PARTICIPANT_DISCONNECTED",
        room_id=participant["room_id"],
        sender=participant["name"],
        sender_id=sender_sid,
        target_language=participant["target_language"],
        disconnect_reason=reason,
        unregister_duration_ms=elapsed_ms(start),
    )

    broadcast_room_status(participant["room_id"])


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    trace(
        "SERVER_STARTING",
        host="0.0.0.0",
        port=5000,
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
        workers=JOB_WORKERS,
    )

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


# import base64
# import binascii
# import logging
# import os
# import time
# import uuid

# from flask import Flask, render_template, request, jsonify
# from flask_socketio import SocketIO, emit, join_room

# from job_manager import AudioJob, JobManager, QueueFullError
# from pipeline import (
#     Config,
#     InputData,
#     LanguageResult,
#     Model,
#     NoSpeechError,
#     PreCompute,
# )
# from room import RoomManager


# logging.basicConfig(
#     level=os.getenv("LOG_LEVEL", "INFO"),
#     format="%(asctime)s %(levelname)s %(name)s: %(message)s",
# )


# # ============================================================
# # APPLICATION CONFIGURATION
# # ============================================================

# app = Flask(__name__)
# app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

# socketio = SocketIO(
#     app,
#     async_mode="threading",
#     cors_allowed_origins=None,
#     max_http_buffer_size=2 * 1024 * 1024,
# )

# MAIN_ROOM = "main_room"

# JOB_WORKERS = int(os.getenv("JOB_WORKERS", "4"))
# JOB_QUEUE_MAX = int(os.getenv("JOB_QUEUE_MAX", "32"))
# JOB_MAX_WAIT_S = float(os.getenv("JOB_MAX_WAIT_S", "6"))

# room_manager = RoomManager(default_room=MAIN_ROOM)

# precompute = PreCompute()
# precompute.run()
# model = Model(precompute)


# # ============================================================
# # HELPERS
# # ============================================================

# def encode_audio(audio_bytes):
#     return base64.b64encode(audio_bytes).decode("utf-8")


# def is_ajax_request():
#     return (
#         request.headers.get("X-Requested-With") == "XMLHttpRequest"
#         or request.accept_mimetypes.best == "application/json"
#     )


# def validate_audio_filename(filename):
#     if not filename or "." not in filename:
#         return False

#     extension = filename.rsplit(".", 1)[-1].lower()
#     return extension in {"wav", "mp3", "m4a", "ogg", "flac", "webm", "aac"}


# def broadcast_room_status(room_id):
#     participants = room_manager.get_room_participants(room_id)
#     languages = room_manager.get_required_languages(room_id)

#     socketio.emit(
#         "room_status",
#         {
#             "connected": True,
#             "room": room_id,
#             "participant_count": len(participants),
#             "required_languages": languages,
#             "participants": [
#                 {
#                     "name": p["name"],
#                     "target_language": p["target_language"],
#                 }
#                 for p in participants
#             ],
#         },
#         to=room_id,
#     )


# def process_audio(audio_bytes, target_languages):
#     """Synchronous helper used by the HTTP upload route."""

#     if not audio_bytes:
#         raise ValueError("Audio data is empty.")

#     if not target_languages:
#         raise ValueError("No registered participants require translation.")

#     output = model.run(
#         InputData(audio=audio_bytes, target_languages=target_languages)
#     )

#     return {
#         "transcript": output.transcript,
#         "translations": output.translations,
#         "audio_by_language": output.output_audio_by_language,
#     }


# # ============================================================
# # JOB PROCESSING (runs on worker threads)
# # ============================================================

# def _base_payload(job: AudioJob) -> dict:
#     meta = job.metadata
#     return {
#         "job_id": job.job_id,
#         "sender_id": meta["sender_sid"],
#         "participant_name": meta["participant_name"],
#         "room_id": meta["room_id"],
#         "chunk_id": meta["chunk_id"],
#         "chunk_number": meta["chunk_number"],
#         "sequence_number": meta["sequence_number"],
#         "captured_at": meta["captured_at"],
#         "elapsed_ms": meta["elapsed_ms"],
#     }


# def _deliver_language(job: AudioJob, transcript: str, result: LanguageResult):
#     """Called the moment ONE language finishes TTS."""

#     recipients = job.recipients.get(result.language, [])
#     base = _base_payload(job)
#     sender_sid = job.metadata["sender_sid"]

#     failed = result.status != "ok"

#     # A TTS failure must not hide the translation: send the text with
#     # no audio and the reason.
#     payload = {
#         **base,
#         "target_language": result.language,
#         "transcript": transcript,
#         "translated_text": result.text,
#         "audio_base64": None if failed else encode_audio(result.audio),
#         "tts_error": result.error if failed else None,
#     }

#     for sid in recipients:
#         if sid == sender_sid:
#             socketio.emit(
#                 "chunk_result", {"success": True, **payload}, to=sid
#             )
#         else:
#             socketio.emit("translated_chunk", payload, to=sid)


# def process_job(job: AudioJob, queue_wait_ms: float) -> str:
#     sender_sid = job.metadata["sender_sid"]
#     base = _base_payload(job)

#     def on_language_ready(transcript, result):
#         _deliver_language(job, transcript, result)

#     try:
#         output = model.run(
#             InputData(audio=job.audio, target_languages=job.target_languages),
#             on_language_ready=on_language_ready,
#         )
#     except NoSpeechError:
#         socketio.emit(
#             "chunk_complete",
#             {**base, "status": "no_speech", "queue_wait_ms": round(queue_wait_ms, 3)},
#             to=sender_sid,
#         )
#         return "no_speech"
#     except Exception as exc:
#         app.logger.exception("Job %s failed.", job.job_id)
#         error = (
#             str(exc) if isinstance(exc, ValueError)
#             else "Audio processing failed. Check server logs."
#         )
#         # Tell every subscriber, not only the sender.
#         for sids in job.recipients.values():
#             for sid in sids:
#                 socketio.emit("chunk_error", {**base, "error": error}, to=sid)
#         return "failed"

#     timings = dict(output.timings_ms)
#     timings["queue_wait_ms"] = round(queue_wait_ms, 3)

#     socketio.emit(
#         "chunk_complete",
#         {
#             **base,
#             "status": output.status,
#             "transcript": output.transcript,
#             "languages": {
#                 code: {
#                     "status": result.status,
#                     "error": result.error,
#                     "tts_ms": result.tts_ms,
#                 }
#                 for code, result in output.language_results.items()
#             },
#             "timings_ms": timings,
#             "api_metrics": output.api_metrics,
#             "since_received_ms": round(
#                 (time.perf_counter() - job.received_at) * 1000, 3
#             ),
#         },
#         to=sender_sid,
#     )

#     return "failed" if output.status == "tts_failed" else "completed"


# def handle_expired(job: AudioJob, queue_wait_ms: float):
#     base = _base_payload(job)
#     socketio.emit(
#         "chunk_error",
#         {
#             **base,
#             "error": "Chunk expired in queue (server overloaded).",
#             "queue_wait_ms": round(queue_wait_ms, 3),
#         },
#         to=job.metadata["sender_sid"],
#     )


# job_manager = JobManager(
#     handler=process_job,
#     on_expired=handle_expired,
#     workers=JOB_WORKERS,
#     max_queue=JOB_QUEUE_MAX,
#     max_wait_s=JOB_MAX_WAIT_S,
# )
# job_manager.start()


# # ============================================================
# # HTTP
# # ============================================================

# @app.route("/", methods=["GET", "POST"])
# def index():
#     if request.method == "GET":
#         return render_template("index.html")

#     audio_file = request.files.get("audio")
#     target_language = request.form.get("target_language", "te").strip().lower()

#     def fail(message, code):
#         if is_ajax_request():
#             return jsonify({"error": message}), code
#         return render_template("index.html", error=message), code

#     if not audio_file or not audio_file.filename:
#         return fail("Please select an audio file.", 400)

#     if not validate_audio_filename(audio_file.filename):
#         return fail("Unsupported audio format.", 400)

#     if target_language not in Config.LANGUAGES:
#         return fail("Unsupported target language.", 400)

#     try:
#         audio_bytes = audio_file.read()

#         if not audio_bytes:
#             raise ValueError("The uploaded audio file is empty.")

#         result = process_audio(audio_bytes, [target_language])

#         response_data = {
#             "success": True,
#             "transcript": result["transcript"],
#             "translated_text": result["translations"][target_language],
#             "audio_base64": encode_audio(
#                 result["audio_by_language"][target_language]
#             ),
#             "target_language": target_language,
#         }

#         if is_ajax_request():
#             return jsonify(response_data)

#         return render_template(
#             "index.html",
#             filename=audio_file.filename,
#             transcript=response_data["transcript"],
#             translated_text=response_data["translated_text"],
#             audio_base64=response_data["audio_base64"],
#             target_language=target_language,
#         )

#     except NoSpeechError:
#         return fail("No speech was recognized in the audio.", 422)
#     except Exception:
#         app.logger.exception("Audio upload processing failed.")
#         return fail("Audio processing failed. Check the server logs.", 500)


# @app.route("/stats")
# def stats():
#     """Live job counters; used by load tests and the dashboard."""

#     return jsonify(job_manager.stats())


# # ============================================================
# # SOCKET EVENTS
# # ============================================================

# @socketio.on("connect")
# def handle_connect(auth=None):
#     app.logger.info("Socket connected: %s", request.sid)

#     emit(
#         "room_status",
#         {
#             "connected": True,
#             "registered": False,
#             "message": "Connected. Please register to join the room.",
#         },
#     )


# @socketio.on("register")
# def handle_register(data):
#     if not isinstance(data, dict):
#         emit(
#             "registration_result",
#             {"success": False, "error": "Registration data must be an object."},
#         )
#         return

#     name = data.get("name")
#     target_language = data.get("target_language")
#     room_id = data.get("room_id", MAIN_ROOM)

#     if not isinstance(target_language, str):
#         emit(
#             "registration_result",
#             {"success": False, "error": "A valid target language is required."},
#         )
#         return

#     target_language = target_language.strip().lower()

#     if target_language not in Config.LANGUAGES:
#         emit(
#             "registration_result",
#             {
#                 "success": False,
#                 "error": f"Unsupported target language: {target_language}",
#             },
#         )
#         return

#     try:
#         participant = room_manager.register(
#             socket_id=request.sid,
#             name=name,
#             target_language=target_language,
#             room_id=room_id,
#         )

#         join_room(participant["room_id"])

#         emit(
#             "registration_result",
#             {
#                 "success": True,
#                 "registered": True,
#                 "socket_id": participant["socket_id"],
#                 "name": participant["name"],
#                 "target_language": participant["target_language"],
#                 "room_id": participant["room_id"],
#                 "required_languages": room_manager.get_required_languages(
#                     participant["room_id"]
#                 ),
#                 "participant_count": room_manager.participant_count(
#                     participant["room_id"]
#                 ),
#             },
#         )

#         broadcast_room_status(participant["room_id"])

#     except (TypeError, ValueError) as exc:
#         emit("registration_result", {"success": False, "error": str(exc)})


# @socketio.on("audio_chunk")
# def handle_audio_chunk(data):
#     """
#     Accept a chunk and queue it. Returns immediately; results are
#     pushed later from worker threads.

#     Payload (new fields are optional, old clients keep working):
#         {
#             "room_id": "main_room",
#             "audio_base64": "...",
#             "chunk_number": 1,
#             "chunk_id": "USER_A_000001",
#             "sequence_number": 1,
#             "captured_at": "...",
#             "elapsed_ms": 2000
#         }
#     """

#     sender_sid = request.sid

#     if not isinstance(data, dict):
#         emit("chunk_error", {"error": "Audio chunk payload must be an object."})
#         return

#     participant = room_manager.get_participant(sender_sid)

#     if participant is None:
#         emit("chunk_error", {"error": "Register before sending audio."})
#         return

#     room_id = data.get("room_id", participant["room_id"])

#     if not isinstance(room_id, str) or not room_id.strip():
#         emit("chunk_error", {"error": "A valid room ID is required."})
#         return

#     if room_id.strip() != participant["room_id"]:
#         emit("chunk_error", {"error": "You are not registered in this room."})
#         return

#     room_id = participant["room_id"]

#     chunk_number = data.get("chunk_number", 0)
#     sequence_number = data.get("sequence_number", chunk_number)
#     chunk_id = data.get("chunk_id") or f"{sender_sid}_{chunk_number}"
#     captured_at = data.get("captured_at")
#     elapsed_ms = data.get("elapsed_ms", 0)

#     if not isinstance(chunk_id, str) or len(chunk_id) > 128:
#         emit("chunk_error", {"chunk_number": chunk_number, "error": "Invalid chunk_id."})
#         return

#     audio_base64 = data.get("audio_base64")

#     if not isinstance(audio_base64, str) or not audio_base64:
#         emit(
#             "chunk_error",
#             {"chunk_number": chunk_number, "chunk_id": chunk_id,
#              "error": "No audio data received."},
#         )
#         return

#     try:
#         audio_bytes = base64.b64decode(audio_base64, validate=True)

#         if not audio_bytes:
#             raise ValueError("The audio chunk is empty.")

#         # ONE consistent snapshot of the room at acceptance time:
#         # which languages are needed and who receives each of them.
#         recipients: dict[str, list[str]] = {}
#         for p in room_manager.get_room_participants(room_id):
#             recipients.setdefault(p["target_language"], []).append(
#                 p["socket_id"]
#             )

#         if not recipients:
#             raise ValueError("No registered participants require translation.")

#         job = AudioJob(
#             job_id=uuid.uuid4().hex[:12],
#             audio=audio_bytes,
#             metadata={
#                 "sender_sid": sender_sid,
#                 "participant_name": participant["name"],
#                 "room_id": room_id,
#                 "chunk_id": chunk_id,
#                 "chunk_number": chunk_number,
#                 "sequence_number": sequence_number,
#                 "captured_at": captured_at,
#                 "elapsed_ms": elapsed_ms,
#                 "source_language": Config.SOURCE_LANGUAGE,
#             },
#             target_languages=sorted(recipients),
#             recipients=recipients,
#         )

#         job_manager.submit(job)

#     except QueueFullError as exc:
#         emit(
#             "chunk_error",
#             {"chunk_number": chunk_number, "chunk_id": chunk_id,
#              "captured_at": captured_at, "error": str(exc)},
#         )
#     except (binascii.Error, ValueError) as exc:
#         emit(
#             "chunk_error",
#             {"chunk_number": chunk_number, "chunk_id": chunk_id,
#              "captured_at": captured_at, "error": str(exc)},
#         )
#     except Exception:
#         app.logger.exception("Could not accept chunk from %s", sender_sid)
#         emit(
#             "chunk_error",
#             {"chunk_number": chunk_number, "chunk_id": chunk_id,
#              "captured_at": captured_at,
#              "error": "Could not accept audio chunk."},
#         )


# @socketio.on("disconnect")
# def handle_disconnect(reason=None):
#     participant = room_manager.unregister(request.sid)

#     if participant is None:
#         return

#     broadcast_room_status(participant["room_id"])


# # ============================================================
# # ENTRY POINT
# # ============================================================

# if __name__ == "__main__":
#     socketio.run(
#         app,
#         host="0.0.0.0",
#         port=5000,
#         # The Werkzeug reloader would start a second process and load
#         # every Whisper instance twice, so it is disabled.
#         debug=os.getenv("FLASK_DEBUG", "0") == "1",
#         use_reloader=False,
#         allow_unsafe_werkzeug=True,
#     )


