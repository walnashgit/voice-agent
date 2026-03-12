from dataclasses import dataclass, field
from threading import Lock


@dataclass
class CostStats:
    stt: float = 0.0
    llm: float = 0.0
    tts: float = 0.0


@dataclass
class MetricsCollector:
    _lock: Lock = field(default_factory=Lock, repr=False)
    _active_sessions: int = 0
    _total_turns: int = 0
    _latency_samples: list[float] = field(default_factory=list)
    _cost: CostStats = field(default_factory=CostStats)

    def session_started(self) -> None:
        with self._lock:
            self._active_sessions += 1

    def session_ended(self) -> None:
        with self._lock:
            self._active_sessions = max(0, self._active_sessions - 1)

    def turn_completed(self, latency_ms: float) -> None:
        with self._lock:
            self._total_turns += 1
            self._latency_samples.append(latency_ms)

    def add_cost(self, stt: float = 0.0, llm: float = 0.0, tts: float = 0.0) -> None:
        with self._lock:
            self._cost.stt += stt
            self._cost.llm += llm
            self._cost.tts += tts

    @property
    def active_sessions(self) -> int:
        with self._lock:
            return self._active_sessions

    @property
    def total_turns(self) -> int:
        with self._lock:
            return self._total_turns

    @property
    def avg_latency_ms(self) -> float:
        with self._lock:
            if not self._latency_samples:
                return 0.0
            return sum(self._latency_samples) / len(self._latency_samples)

    @property
    def cost(self) -> dict[str, float]:
        with self._lock:
            return {
                "stt": round(self._cost.stt, 4),
                "llm": round(self._cost.llm, 4),
                "tts": round(self._cost.tts, 4),
            }

    def get_metrics(self) -> dict:
        with self._lock:
            avg_latency = 0.0
            if self._latency_samples:
                avg_latency = sum(self._latency_samples) / len(self._latency_samples)

            return {
                "active_sessions": self._active_sessions,
                "total_turns": self._total_turns,
                "avg_latency_ms": round(avg_latency, 2),
                "cost": {
                    "stt": round(self._cost.stt, 4),
                    "llm": round(self._cost.llm, 4),
                    "tts": round(self._cost.tts, 4),
                },
            }


# Global metrics collector instance
metrics_collector = MetricsCollector()
