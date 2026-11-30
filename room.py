
import threading
import time
from typing import Any, Dict, List, Optional

from config import Config


class RoomManager:
    """
    Thread-safe manager for participant registration
    and room-related operations.

    Currently supports a single configured default room.
    """

    def __init__(self, default_room: Optional[str] = None) -> None:
        self.default_room = default_room or Config.MAIN_ROOM

        self._participants: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    # --------------------------------------------------
    # PRIVATE HELPERS
    # --------------------------------------------------

    def _resolve_room_id(self, room_id: Optional[str] = None) -> str:
        """Resolve and validate the requested room ID."""

        resolved_room = room_id or self.default_room

        if resolved_room != self.default_room:
            raise ValueError(
                f"Only room '{self.default_room}' is supported."
            )

        return resolved_room

    def _get_room_participants(self, room_id: str) -> List[Dict[str, Any]]:
        """Return copies of participants belonging to a room."""

        return [
            participant.copy()
            for participant in self._participants.values()
            if participant["room_id"] == room_id
        ]

    # --------------------------------------------------
    # REGISTER PARTICIPANT
    # --------------------------------------------------

    def register(
        self,
        socket_id: str,
        name: str,
        target_language: str,
        room_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Register a participant in the configured room."""

        if not socket_id:
            raise ValueError("Socket ID is required.")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Participant name is required.")

        if target_language not in Config.LANGUAGES:
            raise ValueError(
                f"Unsupported language: {target_language}"
            )

        room_id = self._resolve_room_id(room_id)

        participant = {
            "socket_id": socket_id,
            "name": name.strip(),
            "target_language": target_language,
            "room_id": room_id,
            "joined_at": time.time()
        }

        with self._lock:
            self._participants[socket_id] = participant

        return participant.copy()

    # --------------------------------------------------
    # REMOVE PARTICIPANT
    # --------------------------------------------------

    def unregister(self, socket_id: str) -> Optional[Dict[str, Any]]:
        """Remove a participant and return their information."""

        with self._lock:
            participant = self._participants.pop(socket_id, None)

            return participant.copy() if participant else None

    # --------------------------------------------------
    # GET PARTICIPANT
    # --------------------------------------------------

    def get_participant(
        self,
        socket_id: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a participant by socket ID."""

        with self._lock:
            participant = self._participants.get(socket_id)

            return participant.copy() if participant else None

    # --------------------------------------------------
    # GET ROOM PARTICIPANTS
    # --------------------------------------------------

    def get_room_participants(
        self,
        room_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve all participants in the configured room."""

        room_id = self._resolve_room_id(room_id)

        with self._lock:
            return self._get_room_participants(room_id)

    # --------------------------------------------------
    # GET REQUIRED LANGUAGES
    # --------------------------------------------------

    def get_required_languages(
        self,
        room_id: Optional[str] = None
    ) -> List[str]:
        """Return unique target languages used in a room."""

        participants = self.get_room_participants(room_id)

        return list(dict.fromkeys(
            participant["target_language"]
            for participant in participants
        ))

    # --------------------------------------------------
    # GET RECIPIENTS BY LANGUAGE
    # --------------------------------------------------

    def get_recipients(
        self,
        room_id: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """
        Group participant socket IDs by target language.

        Example:
            {
                "te": ["socket_1", "socket_2"],
                "hi": ["socket_3"]
            }
        """

        recipients: Dict[str, List[str]] = {}

        for participant in self.get_room_participants(room_id):
            language = participant["target_language"]

            recipients.setdefault(language, []).append(
                participant["socket_id"]
            )

        return recipients

    # --------------------------------------------------
    # CHECK REGISTRATION
    # --------------------------------------------------

    def is_registered(self, socket_id: str) -> bool:
        """Check whether a socket is registered."""

        with self._lock:
            return socket_id in self._participants

    # --------------------------------------------------
    # PARTICIPANT COUNT
    # --------------------------------------------------

    def participant_count(
        self,
        room_id: Optional[str] = None
    ) -> int:
        """Return the number of participants in a room."""

        return len(self.get_room_participants(room_id))

    # --------------------------------------------------
    # CLEAR ROOM
    # --------------------------------------------------

    def clear(self, room_id: Optional[str] = None) -> int:
        """Remove all participants from a room."""

        room_id = self._resolve_room_id(room_id)

        with self._lock:
            socket_ids = [
                socket_id
                for socket_id, participant in self._participants.items()
                if participant["room_id"] == room_id
            ]

            for socket_id in socket_ids:
                del self._participants[socket_id]

            return len(socket_ids)
