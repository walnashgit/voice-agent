import uuid
from typing import Optional

from app.session.session_state import SessionState
from app.logging import get_logger
from app.metrics.metrics_collector import metrics_collector

logger = get_logger("session")


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def create_session(self, session_id: Optional[str] = None) -> SessionState:
        if session_id is None:
            session_id = str(uuid.uuid4())

        session = SessionState(session_id=session_id)
        self._sessions[session_id] = session
        metrics_collector.session_started()
        logger.info(f"Session created: {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[SessionState]:
        return self._sessions.get(session_id)

    def remove_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            metrics_collector.session_ended()
            logger.info(f"Session removed: {session_id}")
            return True
        return False

    def active_sessions(self) -> int:
        return len(self._sessions)


# Global session manager instance
session_manager = SessionManager()
