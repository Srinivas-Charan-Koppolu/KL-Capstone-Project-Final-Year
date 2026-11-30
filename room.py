
import threading
import time

from config import Config


class RoomManager:
    """
    Thread-safe participant and room manager.

    Current implementation supports the configured default room.
    """

    def __init__(self, default_room=None):

        self.default_room = default_room or Config.MAIN_ROOM

        self.participants = {}

        self.lock = threading.RLock()

    # ------------------------------------------------------
    # REGISTER PARTICIPANT
    # ------------------------------------------------------

    def register(
        self,
        socket_id,
        name,
        target_language,
        room_id=None
    ):
        """
        Register a participant in the default room.
        """

        if not socket_id:
            raise ValueError("Socket ID is required.")

        if not name or not name.strip():
            raise ValueError("Participant name is required.")

        if target_language not in Config.LANGUAGES:
            raise ValueError(
                f"Unsupported language: {target_language}"
            )

        room_id = room_id or self.default_room

        if room_id != self.default_room:
            raise ValueError(
                f"Only room '{self.default_room}' is supported."
            )

        participant = {
            "socket_id": socket_id,
            "name": name.strip(),
            "target_language": target_language,
            "room_id": room_id,
            "joined_at": time.time()
        }

        with self.lock:
            self.participants[socket_id] = participant

        return participant.copy()

    # ------------------------------------------------------
    # REMOVE PARTICIPANT
    # ------------------------------------------------------

    def unregister(self, socket_id):

        with self.lock:
            return self.participants.pop(socket_id, None)

    # ------------------------------------------------------
    # GET PARTICIPANT
    # ------------------------------------------------------

    def get_participant(self, socket_id):

        with self.lock:
            participant = self.participants.get(socket_id)

            return participant.copy() if participant else None

    # ------------------------------------------------------
    # GET ALL ROOM PARTICIPANTS
    # ------------------------------------------------------

    def get_room_participants(self, room_id=None):

        room_id = room_id or self.default_room

        with self.lock:
            return [
                participant.copy()
                for participant in self.participants.values()
                if participant["room_id"] == room_id
            ]

    # ------------------------------------------------------
    # GET REQUIRED LANGUAGES
    # ------------------------------------------------------

    def get_required_languages(self, room_id=None):
        """
        Return unique target languages required by participants.
        """

        participants = self.get_room_participants(room_id)

        return list(dict.fromkeys(
            participant["target_language"]
            for participant in participants
        ))

    # ------------------------------------------------------
    # GET RECIPIENTS BY LANGUAGE
    # ------------------------------------------------------

    def get_recipients(self, room_id=None):
        """
        Group participant socket IDs by target language.

        Example:
        {
            "te": ["socket_1", "socket_2"],
            "hi": ["socket_3"]
        }
        """

        participants = self.get_room_participants(room_id)

        recipients = {}

        for participant in participants:

            language = participant["target_language"]

            recipients.setdefault(language, []).append(
                participant["socket_id"]
            )

        return recipients

    # ------------------------------------------------------
    # CHECK PARTICIPANT REGISTRATION
    # ------------------------------------------------------

    def is_registered(self, socket_id):

        with self.lock:
            return socket_id in self.participants

    # ------------------------------------------------------
    # PARTICIPANT COUNT
    # ------------------------------------------------------

    def participant_count(self, room_id=None):

        return len(self.get_room_participants(room_id))

    # ------------------------------------------------------
    # CLEAR ROOM
    # ------------------------------------------------------

    def clear(self, room_id=None):
        """
        Remove all participants from the selected room.
        """

        room_id = room_id or self.default_room

        with self.lock:

            socket_ids = [
                socket_id
                for socket_id, participant in self.participants.items()
                if participant["room_id"] == room_id
            ]

            for socket_id in socket_ids:
                del self.participants[socket_id]

            return len(socket_ids)
