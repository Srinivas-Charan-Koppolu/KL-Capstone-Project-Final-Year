import base64
import binascii
import threading

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit, join_room

from pipeline import Config, InputData, PreCompute, Model
from room import RoomManager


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

# Room participant registration and lookup.
room_manager = RoomManager(default_room=MAIN_ROOM)

# Initialize pipeline resources once.
precompute = PreCompute()
precompute.run()

model = Model(precompute)

# The shared Whisper model and pipeline are protected against
# concurrent access. This serializes processing requests.
model_lock = threading.Lock()


# ============================================================
# PIPELINE INTEGRATION
# ============================================================

def process_audio(audio_bytes, target_languages):
    """
    Process audio once for all requested target languages.

    Args:
        audio_bytes: Original audio bytes.
        target_languages: Unique language codes requested
                          by registered participants.

    Returns:
        Dictionary containing transcript, translations,
        and generated audio bytes indexed by language code.
    """

    if not audio_bytes:
        raise ValueError("Audio data is empty.")

    if not target_languages:
        raise ValueError(
            "No registered participants require translation."
        )

    input_data = InputData(
        audio=audio_bytes,
        target_languages=target_languages,
    )

    with model_lock:
        output_data = model.run(input_data)

    return {
        "transcript": output_data.transcript,
        "translations": output_data.translations,
        "audio_by_language": (
            output_data.output_audio_by_language
        ),
    }


def encode_audio(audio_bytes):
    """Convert audio bytes into a Base64 string for JSON."""

    return base64.b64encode(audio_bytes).decode("utf-8")


def is_ajax_request():
    """Determine whether an upload expects a JSON response."""

    return (
        request.headers.get("X-Requested-With")
        == "XMLHttpRequest"
        or request.accept_mimetypes.best == "application/json"
    )


def validate_audio_filename(filename):
    """Check whether the uploaded filename has a supported extension."""

    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[-1].lower()

    allowed_extensions = {
        "wav",
        "mp3",
        "m4a",
        "ogg",
        "flac",
        "webm",
        "aac",
    }

    return extension in allowed_extensions


def broadcast_room_status(room_id):
    """Broadcast the current room participant information."""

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
                    "name": participant["name"],
                    "target_language": (
                        participant["target_language"]
                    ),
                }
                for participant in participants
            ],
        },
        to=room_id,
    )


# ============================================================
# HTTP AUDIO UPLOAD
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    audio_file = request.files.get("audio")

    target_language = request.form.get(
        "target_language",
        "te",
    ).strip().lower()

    if not audio_file or not audio_file.filename:
        message = "Please select an audio file."

        if is_ajax_request():
            return jsonify({"error": message}), 400

        return render_template(
            "index.html",
            error=message,
        ), 400

    if not validate_audio_filename(audio_file.filename):
        message = "Unsupported audio format."

        if is_ajax_request():
            return jsonify({"error": message}), 400

        return render_template(
            "index.html",
            error=message,
        ), 400

    if target_language not in Config.LANGUAGES:
        message = "Unsupported target language."

        if is_ajax_request():
            return jsonify({"error": message}), 400

        return render_template(
            "index.html",
            error=message,
        ), 400

    try:
        audio_bytes = audio_file.read()

        if not audio_bytes:
            raise ValueError("The uploaded audio file is empty.")

        result = process_audio(
            audio_bytes=audio_bytes,
            target_languages=[target_language],
        )

        transcript = result["transcript"]
        translated_text = result["translations"][target_language]
        translated_audio = result["audio_by_language"][
            target_language
        ]

        audio_base64 = encode_audio(translated_audio)

        response_data = {
            "success": True,
            "transcript": transcript,
            "translated_text": translated_text,
            "audio_base64": audio_base64,
            "target_language": target_language,
        }

        if is_ajax_request():
            return jsonify(response_data)

        return render_template(
            "index.html",
            filename=audio_file.filename,
            transcript=transcript,
            translated_text=translated_text,
            audio_base64=audio_base64,
            target_language=target_language,
        )

    except Exception:
        app.logger.exception(
            "Audio upload processing failed."
        )

        message = (
            "Audio processing failed. "
            "Check the server logs."
        )

        if is_ajax_request():
            return jsonify({"error": message}), 500

        return render_template(
            "index.html",
            error=message,
        ), 500


# ============================================================
# SOCKET CONNECTION
# ============================================================

@socketio.on("connect")
def handle_connect(auth=None):
    """
    Establish the socket connection.

    The client must register before sending audio.
    """

    app.logger.info(
        "Socket connected: %s",
        request.sid,
    )

    emit(
        "room_status",
        {
            "connected": True,
            "registered": False,
            "message": "Connected. Please register to join the room.",
        },
    )


# ============================================================
# CLIENT REGISTRATION
# ============================================================

@socketio.on("register")
def handle_register(data):
    """
    Register a participant.

    Expected payload:
        {
            "name": "Srinivas",
            "target_language": "te",
            "room_id": "main_room"
        }
    """

    if not isinstance(data, dict):
        emit(
            "registration_result",
            {
                "success": False,
                "error": "Registration data must be an object.",
            },
        )
        return

    name = data.get("name")
    target_language = data.get("target_language")
    room_id = data.get("room_id", MAIN_ROOM)

    if not isinstance(target_language, str):
        emit(
            "registration_result",
            {
                "success": False,
                "error": "A valid target language is required.",
            },
        )
        return

    target_language = target_language.strip().lower()

    if target_language not in Config.LANGUAGES:
        emit(
            "registration_result",
            {
                "success": False,
                "error": (
                    f"Unsupported target language: "
                    f"{target_language}"
                ),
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
                "target_language": (
                    participant["target_language"]
                ),
                "room_id": participant["room_id"],
                "required_languages": (
                    room_manager.get_required_languages(
                        participant["room_id"]
                    )
                ),
                "participant_count": (
                    room_manager.participant_count(
                        participant["room_id"]
                    )
                ),
            },
        )

        broadcast_room_status(participant["room_id"])

        app.logger.info(
            "Registered participant '%s' (%s) in room '%s'",
            participant["name"],
            participant["target_language"],
            participant["room_id"],
        )

    except (TypeError, ValueError) as exc:
        emit(
            "registration_result",
            {
                "success": False,
                "error": str(exc),
            },
        )


# ============================================================
# LIVE AUDIO CHUNK PROCESSING
# ============================================================

@socketio.on("audio_chunk")
def handle_audio_chunk(data):
    """
    Process an incoming audio chunk.

    Expected payload:
        {
            "room_id": "main_room",
            "audio_base64": "...",
            "chunk_number": 1,
            "captured_at": "...",
            "elapsed_ms": 2000
        }

    The sender does NOT provide a target language here.
    Target languages come from registered room participants.
    """

    sender_sid = request.sid

    if not isinstance(data, dict):
        emit(
            "chunk_error",
            {
                "error": "Audio chunk payload must be an object.",
            },
        )
        return

    participant = room_manager.get_participant(sender_sid)

    if participant is None:
        emit(
            "chunk_error",
            {
                "error": "Register before sending audio.",
            },
        )
        return

    room_id = data.get("room_id", participant["room_id"])

    if not isinstance(room_id, str) or not room_id.strip():
        emit(
            "chunk_error",
            {
                "error": "A valid room ID is required.",
            },
        )
        return

    room_id = room_id.strip()

    # A registered participant cannot send audio into
    # a room they did not register for.
    if room_id != participant["room_id"]:
        emit(
            "chunk_error",
            {
                "error": "You are not registered in this room.",
            },
        )
        return

    chunk_number = data.get("chunk_number", 0)
    captured_at = data.get("captured_at")
    elapsed_ms = data.get("elapsed_ms", 0)

    audio_base64 = data.get("audio_base64")

    if not isinstance(audio_base64, str) or not audio_base64:
        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "error": "No audio data received.",
            },
        )
        return

    try:
        audio_bytes = base64.b64decode(
            audio_base64,
            validate=True,
        )

        if not audio_bytes:
            raise ValueError("The audio chunk is empty.")

        # Obtain the unique languages from registered clients.
        target_languages = room_manager.get_required_languages(
            room_id
        )

        if not target_languages:
            raise ValueError(
                "No registered participants require translation."
            )

        # Run ASR, translation, and TTS once for this chunk.
        result = process_audio(
            audio_bytes=audio_bytes,
            target_languages=target_languages,
        )

        transcript = result["transcript"]
        translations = result["translations"]
        audio_by_language = result["audio_by_language"]

        # Route each translation only to subscribers who
        # registered for that target language.
        for language_code in target_languages:
            translated_text = translations.get(language_code)
            translated_audio = audio_by_language.get(
                language_code
            )

            if not translated_text or not translated_audio:
                app.logger.error(
                    "Missing output for language '%s', chunk %s",
                    language_code,
                    chunk_number,
                )
                continue

            payload = {
                "sender_id": sender_sid,
                "room_id": room_id,
                "chunk_number": chunk_number,
                "captured_at": captured_at,
                "elapsed_ms": elapsed_ms,
                "target_language": language_code,
                "transcript": transcript,
                "translated_text": translated_text,
                "audio_base64": encode_audio(translated_audio),
            }

            recipients = room_manager.get_recipients(
                target_language=language_code,
                room_id=room_id,
            )

            for recipient in recipients:
                recipient_sid = recipient["socket_id"]

                if recipient_sid == sender_sid:
                    # The sender receives their own requested
                    # translation through chunk_result.
                    socketio.emit(
                        "chunk_result",
                        {
                            "success": True,
                            **payload,
                        },
                        to=recipient_sid,
                    )
                else:
                    # Other subscribers receive only the
                    # language they registered to hear.
                    socketio.emit(
                        "translated_chunk",
                        payload,
                        to=recipient_sid,
                    )

        app.logger.info(
            "Processed chunk %s for room '%s'; languages: %s",
            chunk_number,
            room_id,
            target_languages,
        )

    except (binascii.Error, ValueError) as exc:
        app.logger.warning(
            "Invalid audio chunk from %s: %s",
            sender_sid,
            exc,
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "captured_at": captured_at,
                "error": str(exc),
            },
        )

    except Exception:
        app.logger.exception(
            "Audio chunk processing failed for socket %s",
            sender_sid,
        )

        emit(
            "chunk_error",
            {
                "chunk_number": chunk_number,
                "captured_at": captured_at,
                "error": "Audio processing failed. Check server logs.",
            },
        )


# ============================================================
# SOCKET DISCONNECTION
# ============================================================

@socketio.on("disconnect")
def handle_disconnect(reason=None):
    participant = room_manager.unregister(request.sid)

    if participant is None:
        app.logger.info(
            "Unregistered socket disconnected: %s",
            request.sid,
        )
        return

    room_id = participant["room_id"]

    app.logger.info(
        "Participant '%s' disconnected from room '%s'",
        participant["name"],
        room_id,
    )

    broadcast_room_status(room_id)


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    socketio.run(
        app,
        host="0.0.0.0",
        port=5000,
        debug=True,
        allow_unsafe_werkzeug=True,
    )
