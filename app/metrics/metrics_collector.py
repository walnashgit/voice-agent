from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.pipeline.turn_trace import TurnTrace


@dataclass
class CostStats:
    stt: float = 0.0
    llm: float = 0.0
    tts: float = 0.0


def _avg(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return sum(samples) / len(samples)


@dataclass
class LatencyStats:
    """Accumulates per-stage latency samples across all turns."""
    # Speech detection
    speech_capture_delay: list[float] = field(default_factory=list)
    endpointing_latency: list[float] = field(default_factory=list)
    # STT
    stt_ttfb: list[float] = field(default_factory=list)
    stt_final_latency: list[float] = field(default_factory=list)
    # Pipeline orchestration
    orchestrator_delay: list[float] = field(default_factory=list)
    # LLM
    llm_ttft: list[float] = field(default_factory=list)
    llm_generation_time: list[float] = field(default_factory=list)
    llm_total_latency: list[float] = field(default_factory=list)
    # TTS
    tts_ttfa: list[float] = field(default_factory=list)
    tts_synthesis_time: list[float] = field(default_factory=list)
    tts_total_latency: list[float] = field(default_factory=list)
    # Playback
    audio_playback_delay: list[float] = field(default_factory=list)
    # End-to-end
    response_latency: list[float] = field(default_factory=list)

    def record(self, trace: TurnTrace) -> None:
        """Append non-None metrics from a TurnTrace."""
        metrics = trace.latency_metrics_dict()
        for key, value in metrics.items():
            if value is not None:
                getattr(self, key).append(value)

    def averages(self) -> dict[str, float]:
        """Return average of each metric in milliseconds."""
        return {
            "speech_capture_delay": round(_avg(self.speech_capture_delay), 2),
            "endpointing_latency": round(_avg(self.endpointing_latency), 2),
            "stt_ttfb": round(_avg(self.stt_ttfb), 2),
            "stt_final_latency": round(_avg(self.stt_final_latency), 2),
            "orchestrator_delay": round(_avg(self.orchestrator_delay), 2),
            "llm_ttft": round(_avg(self.llm_ttft), 2),
            "llm_generation_time": round(_avg(self.llm_generation_time), 2),
            "llm_total_latency": round(_avg(self.llm_total_latency), 2),
            "tts_ttfa": round(_avg(self.tts_ttfa), 2),
            "tts_synthesis_time": round(_avg(self.tts_synthesis_time), 2),
            "tts_total_latency": round(_avg(self.tts_total_latency), 2),
            "audio_playback_delay": round(_avg(self.audio_playback_delay), 2),
            "response_latency": round(_avg(self.response_latency), 2),
        }


@dataclass
class MetricsCollector:
    _lock: Lock = field(default_factory=Lock, repr=False)
    _active_sessions: int = 0
    _total_turns: int = 0
    _latency_stats: LatencyStats = field(default_factory=LatencyStats)
    _cost: CostStats = field(default_factory=CostStats)

    def session_started(self) -> None:
        with self._lock:
            self._active_sessions += 1

    def session_ended(self) -> None:
        with self._lock:
            self._active_sessions = max(0, self._active_sessions - 1)

    def turn_completed(self, trace: TurnTrace) -> None:
        """Record a completed turn's latency trace."""
        with self._lock:
            self._total_turns += 1
            self._latency_stats.record(trace)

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
    def cost(self) -> dict[str, float]:
        with self._lock:
            return {
                "stt": round(self._cost.stt, 4),
                "llm": round(self._cost.llm, 4),
                "tts": round(self._cost.tts, 4),
                "total": round(self._cost.stt + self._cost.llm + self._cost.tts, 4),
            }

    def get_metrics(self) -> dict:
        with self._lock:
            avgs = self._latency_stats.averages()
            return {
                "active_sessions": self._active_sessions,
                "total_turns": self._total_turns,
                "avg_latency_ms": avgs["response_latency"],
                "latency": avgs,
                "cost": {
                    "stt": round(self._cost.stt, 4),
                    "llm": round(self._cost.llm, 4),
                    "tts": round(self._cost.tts, 4),
                    "total": round(self._cost.stt + self._cost.llm + self._cost.tts, 4),
                },
            }


# Global metrics collector instance
metrics_collector = MetricsCollector()
