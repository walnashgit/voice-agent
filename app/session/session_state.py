from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class SessionState:
    session_id: str
    start_time: datetime = field(default_factory=datetime.now)
    turn_count: int = 0
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    total_stt_cost: float = 0.0
    total_llm_cost: float = 0.0
    total_tts_cost: float = 0.0

    def increment_turn(self) -> None:
        self.turn_count += 1

    def add_turn_cost(self, stt: float, llm: float, tts: float) -> None:
        self.total_stt_cost += stt
        self.total_llm_cost += llm
        self.total_tts_cost += tts

    @property
    def total_cost(self) -> float:
        return self.total_stt_cost + self.total_llm_cost + self.total_tts_cost

    def add_message(self, role: str, content: str) -> None:
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })
