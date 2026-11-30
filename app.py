
import atexit
import base64
import binascii
import logging
import os
import time

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit, join_room, leave_room

from config import Config
from pipeline import (
    InputData,
    Model,
    NoSpeechError,
    PreCompute
)
from room import RoomManager
from job_manager import AudioJob, JobManager


# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================================
# FLASK AND SOCKET.IO
# ==========================================================

app = Flask(__name__)

app.config["SECRET_KEY"] = Config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

socketio = SocketIO(
    app,
    async_mode="threading",
    max_http_buffer_size=Config.SOCKETIO_MAX_HTTP_BUFFER_SIZE,
    cors_allowed_origins="*"
)


# ==========================================================
# INITIALIZE SHARED COMPONENTS
# ==========================================================

precompute = PreCompute().run()

model = Model(precompute)

room_manager = RoomManager(
    default_room=Config.MAIN_ROOM
)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def encode_audio(audio_bytes):
    """Convert audio bytes into Base64 text."""

    if not audio_bytes:
        return None

    return base64.b64encode(audio_bytes).decode("utf-8")


def decode_audio(audio_base64):
    """Decode Base64 audio received from the frontend."""

    if not audio_base64:
        raise ValueError("Audio data is missing.")

    try:
        return base64.b64decode(
            audio_base64,
            validate=True
        )

    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid Base64 audio data.") from exc


def broadcast_room_status():
    """Broadcast current room participants."""

    participants = room_manager.get_room_participants()

    socketio.emit(
        "room_status",
        {
            "room_id": Config.MAIN_ROOM,
            "participants": participants,
            "participant_count": len(participants)
        },
        to=Config.MAIN_ROOM
    )


def get_job_metadata(job):
    """Extract common metadata for outgoing events."""

    return {
        "job_id": job.job_id,
        "chunk_id": job.metadata.get("chunk_id"),
        "chunk_number": job.metadata.get("chunk_number"),
        "sender_id": job.metadata.get("sender_id"),
        "captured_at": job.metadata.get("captured_at")
    }


# ==========================================================
# PROCESS ONE AUDIO JOB
# ==========================================================

def process_job(job):
    """
    Process one audio chunk.

    Pipeline:
        Audio -> Whisper -> Translation -> Edge TTS

    Each translated language is delivered as soon as its
    synthesis completes.
    """

    sender_sid = job.metadata.get("sender_id")

    metadata = get_job_metadata(job)

    start_time = time.perf_counter()

    language_status = {}

    def on_language_ready(language, audio, tts_time):
        """
        Called whenever one language's audio is ready.
        """

        audio_base64 = encode_audio(audio)

        payload = {
            **metadata,
            "language": language,
            "audio": audio_base64,
            "audio_base64": audio_base64,
            "tts_time": tts_time,
            "captured_at": job.metadata.get("captured_at")
        }

        # Send the result to the original speaker.
        if sender_sid:
            socketio.emit(
                "chunk_result",
                payload,
                to=sender_sid
            )

        # Send the translated audio to participants
        # who registered for this language.
        recipients = job.recipients.get(language, [])

        for recipient_sid in recipients:

            if recipient_sid == sender_sid:
                continue

            socketio.emit(
                "translated_chunk",
                payload,
                to=recipient_sid
            )

    try:

        output = model.run(
            InputData(
                audio=job.audio,
                target_languages=job.target_languages,
                metadata=job.metadata
            ),
            on_language_ready=on_language_ready
        )

        for language, result in output.results.items():

            language_status[language] = result.status

        elapsed_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        # Final acknowledgement to the sender.
        if sender_sid:

            socketio.emit(
                "chunk_complete",
                {
                    **metadata,
                    "transcript": output.transcript,
                    "status": output.status,
                    "language_status": language_status,
                    "timings": output.timings,
                    "api_metrics": output.api_metrics,
                    "queue_wait_ms": round(
                        (time.perf_counter() - job.received_at) * 1000
                    ) - elapsed_ms,
                    "processing_time_ms": elapsed_ms,
                    "since_received_ms": round(
                        (time.perf_counter() - job.received_at) * 1000
                    )
                },
                to=sender_sid
            )

        logger.info(
            "Job %s completed with status %s in %.2f ms",
            job.job_id,
            output.status,
            elapsed_ms
        )

    except NoSpeechError as exc:

        if sender_sid:

            socketio.emit(
                "chunk_complete",
                {
                    **metadata,
                    "status": "no_speech",
                    "message": str(exc)
                },
                to=sender_sid
            )

    except Exception as exc:

        logger.exception(
            "Audio processing failed for job %s",
            job.job_id
        )

        error_payload = {
            **metadata,
            "error": str(exc),
            "status": "failed"
        }

        # Notify the sender.
        if sender_sid:
            socketio.emit(
                "chunk_error",
                error_payload,
                to=sender_sid
            )

        # Notify the other intended recipients.
        notified = set()

        for recipient_list in job.recipients.values():

            for recipient_sid in recipient_list:

                if recipient_sid == sender_sid:
                    continue

                if recipient_sid in notified:
                    continue

                notified.add(recipient_sid)

                socketio.emit(
                    "chunk_error",
                    error_payload,
                    to=recipient_sid
                )


# ==========================================================
# JOB MANAGER
# ==========================================================

job_manager = JobManager(
    handler=process_job,
    workers=Config.JOB_WORKERS,
    max_queue=Config.JOB_QUEUE_MAX,
    max_wait_s=Config.JOB_MAX_WAIT_S
)


# ==========================================================
# HTTP ROUTES
# ==========================================================

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":
        return render_template("index.html")

    # File upload endpoint.
    uploaded_file = request.files.get("audio")

    if not uploaded_file:
        return jsonify({
            "error": "No audio file provided."
        }), 400

    audio_bytes = uploaded_file.read()

    if not audio_bytes:
        return jsonify({
            "error": "Uploaded audio file is empty."
        }), 400

    target_language = request.form.get(
        "target_language",
        "te"
    )

    if target_language not in Config.LANGUAGES:
        return jsonify({
            "error": "Unsupported target language."
        }), 400

    try:

        output = model.run(
            InputData(
                audio=audio_bytes,
                target_languages=[target_language]
            )
        )

        result = output.results[target_language]

        return jsonify({
            "transcript": output.transcript,
            "translation": result.text,
            "audio": encode_audio(result.audio),
            "language": target_language,
            "status": output.status,
            "timings": output.timings
        })

    except NoSpeechError as exc:

        return jsonify({
            "error": str(exc),
            "status": "no_speech"
        }), 422

    except Exception as exc:

        logger.exception("File processing failed.")

        return jsonify({
            "error": str(exc)
        }), 500


@app.route("/stats", methods=["GET"])
def stats():

    return jsonify({
        "jobs": job_manager.get_stats(),
        "participants": room_manager.participant_count(),
        "required_languages": room_manager.get_required_languages()
    })


# ==========================================================
# SOCKET.IO EVENTS
# ==========================================================

@socketio.on("connect")
def handle_connect():

    logger.info(
        "Client connected: %s",
        request.sid
    )

    emit(
        "connection_status",
        {
            "connected": True,
            "socket_id": request.sid
        }
    )


@socketio.on("register")
def handle_register(data):

    data = data or {}

    name = data.get("name", "").strip()

    target_language = data.get(
        "target_language",
        "te"
    )

    room_id = data.get(
        "room_id",
        Config.MAIN_ROOM
    )

    try:

        participant = room_manager.register(
            socket_id=request.sid,
            name=name,
            target_language=target_language,
            room_id=room_id
        )

        join_room(Config.MAIN_ROOM)

        emit(
            "registration_result",
            {
                "success": True,
                "participant": participant
            }
        )

        broadcast_room_status()

        logger.info(
            "Participant registered: %s (%s)",
            name,
            target_language
        )

    except ValueError as exc:

        emit(
            "registration_result",
            {
                "success": False,
                "error": str(exc)
            }
        )


@socketio.on("audio_chunk")
def handle_audio_chunk(data):

    data = data or {}

    participant = room_manager.get_participant(
        request.sid
    )

    if not participant:

        emit(
            "chunk_error",
            {
                "error": "Please register before sending audio."
            }
        )

        return

    try:

        audio_base64 = data.get(
            "audio_base64",
            data.get("audio")
        )

        audio_bytes = decode_audio(audio_base64)

        if len(audio_bytes) > Config.MAX_CONTENT_LENGTH:
            raise ValueError("Audio chunk exceeds the size limit.")

        # Snapshot participants and language requirements
        # at the moment this chunk is accepted.
        recipients = room_manager.get_recipients()

        target_languages = list(recipients.keys())

        # Include the sender's language if not already present.
        sender_language = participant["target_language"]

        if sender_language not in target_languages:
            target_languages.append(sender_language)

        metadata = {
            "sender_id": request.sid,
            "participant_name": participant["name"],
            "room_id": participant["room_id"],
            "chunk_id": data.get("chunk_id"),
            "chunk_number": data.get("chunk_number"),
            "sequence_number": data.get(
                "sequence_number",
                data.get("chunk_number")
            ),
            "captured_at": data.get("captured_at"),
            "received_at": time.time()
        }

        job = AudioJob(
            audio=audio_bytes,
            metadata=metadata,
            target_languages=target_languages,
            recipients=recipients
        )

        job_manager.submit(job)

        emit(
            "chunk_accepted",
            {
                "job_id": job.job_id,
                "chunk_id": metadata["chunk_id"],
                "chunk_number": metadata["chunk_number"],
                "status": "queued"
            }
        )

    except ValueError as exc:

        emit(
            "chunk_error",
            {
                "error": str(exc),
                "chunk_id": data.get("chunk_id")
            }
        )

    except Exception as exc:

        logger.exception("Unable to submit audio chunk.")

        emit(
            "chunk_error",
            {
                "error": str(exc),
                "chunk_id": data.get("chunk_id")
            }
        )


@socketio.on("disconnect")
def handle_disconnect(reason=None):

    participant = room_manager.unregister(
        request.sid
    )

    leave_room(Config.MAIN_ROOM)

    if participant:

        logger.info(
            "Participant disconnected: %s",
            participant["name"]
        )

        broadcast_room_status()


# ==========================================================
# SHUTDOWN
# ==========================================================

def shutdown():

    logger.info("Shutting down job manager...")

    job_manager.shutdown(wait=True)


atexit.register(shutdown)


# ==========================================================
# APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    socketio.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )
