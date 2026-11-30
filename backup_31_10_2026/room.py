import threading
from typing import Optional


class RoomManager:
    """
    Manages participants registered in a room.

    Each participant contains:
        - socket_id
        - name
        - target_language
        - room_id
    """

    def __init__(self, default_room: str = "main_room"):
        self.default_room = default_room

        # Stores participants using socket_id as the key.
        self._participants: dict[str, dict] = {}

        # Protects participant data during concurrent socket events.
        self._lock = threading.RLock()

    def register(
        self,
        socket_id: str,
        name: str,
        target_language: str,
        room_id: Optional[str] = None,
    ) -> dict:
        """
        Register a participant or update their registration.

        Returns a copy of the registered participant.
        """

        if not isinstance(socket_id, str) or not socket_id.strip():
            raise ValueError("A valid socket ID is required.")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Participant name is required.")

        if not isinstance(target_language, str) or not target_language.strip():
            raise ValueError("Target language is required.")

        if room_id is not None and not isinstance(room_id, str):
            raise ValueError("Room ID must be a string.")

        socket_id = socket_id.strip()
        name = name.strip()
        target_language = target_language.strip().lower()
        room_id = (room_id or self.default_room).strip()

        if len(name) > 80:
            raise ValueError("Participant name cannot exceed 80 characters.")

        if not room_id:
            raise ValueError("Room ID is required.")

        # This implementation supports the configured room only.
        if room_id != self.default_room:
            raise ValueError("Invalid room ID.")

        participant = {
            "socket_id": socket_id,
            "name": name,
            "target_language": target_language,
            "room_id": room_id,
        }

        with self._lock:
            self._participants[socket_id] = participant

            return participant.copy()

    def unregister(self, socket_id: str) -> Optional[dict]:
        """
        Remove a participant when they disconnect.

        Returns the removed participant, or None if not registered.
        """

        with self._lock:
            participant = self._participants.pop(socket_id, None)

            return participant.copy() if participant else None

    def get_participant(self, socket_id: str) -> Optional[dict]:
        """Return a participant by socket ID."""

        with self._lock:
            participant = self._participants.get(socket_id)

            return participant.copy() if participant else None

    def get_room_participants(
        self,
        room_id: Optional[str] = None,
    ) -> list[dict]:
        """Return all registered participants in the specified room."""

        room_id = room_id or self.default_room

        with self._lock:
            return [
                participant.copy()
                for participant in self._participants.values()
                if participant["room_id"] == room_id
            ]

    def get_required_languages(
        self,
        room_id: Optional[str] = None,
    ) -> list[str]:
        """
        Return unique target languages required by room participants.

        Example:
            ["te", "hi", "te", "ta"] -> ["hi", "ta", "te"]
        """

        participants = self.get_room_participants(room_id)

        return sorted({
            participant["target_language"]
            for participant in participants
        })

    def get_recipients(
        self,
        target_language: str,
        room_id: Optional[str] = None,
        exclude_socket_id: Optional[str] = None,
    ) -> list[dict]:
        """
        Return participants who want the specified target language.

        Optionally exclude a socket, such as the audio sender.
        """

        target_language = target_language.strip().lower()
        room_id = room_id or self.default_room

        with self._lock:
            return [
                participant.copy()
                for participant in self._participants.values()
                if (
                    participant["room_id"] == room_id
                    and participant["target_language"] == target_language
                    and participant["socket_id"] != exclude_socket_id
                )
            ]

    def is_registered(self, socket_id: str) -> bool:
        """Check whether a socket has registered."""

        with self._lock:
            return socket_id in self._participants

    def participant_count(
        self,
        room_id: Optional[str] = None,
    ) -> int:
        """Return the number of registered participants in a room."""

        return len(self.get_room_participants(room_id))
