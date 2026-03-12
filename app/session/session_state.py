from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class SessionState:
    session_id: str
    start_time: datetime = field(default_factory=datetime.now)
    turn_count: int = 0
    conversation_history: list[dict[str, Any]] = field(default_factory=list)

    def increment_turn(self) -> None:
        self.turn_count += 1

    def add_message(self, role: str, content: str) -> None:
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })
