import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.logging import get_logger

logger = get_logger("trace")


def _now() -> float:
    """High-resolution monotonic timestamp."""
    return time.monotonic()


@dataclass
class TurnTrace:
    """Collects all timestamps for a single conversation turn and computes latency metrics.

    Timestamps are recorded using time.monotonic() for high-resolution,
    monotonically increasing values that are immune to clock adjustments.
    """

    turn_id: str = ""

    # USER / VAD
    user_speech_start_ts: Optional[float] = None
    user_speech_end_ts: Optional[float] = None
    user_perceived_speech_start_ts: Optional[float] = None

    # STT
    stt_stream_start_ts: Optional[float] = None
    stt_first_token_ts: Optional[float] = None
    stt_final_ts: Optional[float] = None

    # LLM
    llm_request_ts: Optional[float] = None
    llm_first_token_ts: Optional[float] = None
    llm_last_token_ts: Optional[float] = None

    # TTS
    tts_request_ts: Optional[float] = None
    tts_first_audio_ts: Optional[float] = None
    tts_last_audio_ts: Optional[float] = None

    # PLAYBACK
    bot_audio_play_ts: Optional[float] = None

    # -- Recording helpers --
    # Each accepts an optional explicit timestamp (e.g. captured at the source)
    # and falls back to _now() if not provided.
    # "first occurrence" helpers are no-ops if already set.

    def mark_user_speech_start(self, ts: Optional[float] = None) -> None:
        if self.user_speech_start_ts is None:
            self.user_speech_start_ts = ts or _now()

    def mark_user_perceived_speech_start(self, ts: Optional[float] = None) -> None:
        if self.user_perceived_speech_start_ts is None:
            self.user_perceived_speech_start_ts = ts or _now()

    def mark_user_speech_end(self, ts: Optional[float] = None) -> None:
        self.user_speech_end_ts = ts or _now()

    def mark_stt_stream_start(self, ts: Optional[float] = None) -> None:
        if self.stt_stream_start_ts is None:
            logger.debug(f"STT stream start timestamp: {ts}")
            self.stt_stream_start_ts = ts or _now()

    def mark_stt_first_token(self, ts: Optional[float] = None) -> None:
        if self.stt_first_token_ts is None:
            logger.debug(f"STT first token timestamp: {ts}")
            self.stt_first_token_ts = ts or _now()

    def mark_stt_final(self, ts: Optional[float] = None) -> None:
        self.stt_final_ts = ts or _now()

    def mark_llm_request(self, ts: Optional[float] = None) -> None:
        self.llm_request_ts = ts or _now()

    def mark_llm_first_token(self, ts: Optional[float] = None) -> None:
        if self.llm_first_token_ts is None:
            self.llm_first_token_ts = ts or _now()

    def mark_llm_last_token(self, ts: Optional[float] = None) -> None:
        self.llm_last_token_ts = ts or _now()

    def mark_tts_request(self, ts: Optional[float] = None) -> None:
        if self.tts_request_ts is None:
            self.tts_request_ts = ts or _now()

    def mark_tts_first_audio(self, ts: Optional[float] = None) -> None:
        if self.tts_first_audio_ts is None:
            self.tts_first_audio_ts = ts or _now()

    def mark_tts_last_audio(self, ts: Optional[float] = None) -> None:
        self.tts_last_audio_ts = ts or _now()

    def mark_bot_audio_play(self, ts: Optional[float] = None) -> None:
        if self.bot_audio_play_ts is None:
            self.bot_audio_play_ts = ts or _now()

    # -- Computed latency metrics (all in milliseconds, None if data missing) --

    def _delta_ms(self, end: Optional[float], start: Optional[float]) -> Optional[float]:
        if end is not None and start is not None:
            return round((end - start) * 1000, 2)
        return None

    # Speech detection
    @property
    def speech_capture_delay(self) -> Optional[float]:
        return self._delta_ms(self.stt_stream_start_ts, self.user_speech_start_ts)

    @property
    def endpointing_latency(self) -> Optional[float]:
        return self._delta_ms(self.stt_final_ts, self.user_speech_end_ts)

    # STT
    @property
    def stt_ttfb(self) -> Optional[float]:
        return self._delta_ms(self.stt_first_token_ts, self.stt_stream_start_ts)

    @property
    def stt_perceived_ttfb(self) -> Optional[float]:
        return self._delta_ms(self.stt_first_token_ts, self.user_perceived_speech_start_ts)

    @property
    def stt_final_latency(self) -> Optional[float]:
        return self._delta_ms(self.stt_final_ts, self.user_speech_end_ts)

    # Pipeline orchestration
    @property
    def orchestrator_delay(self) -> Optional[float]:
        return self._delta_ms(self.llm_request_ts, self.stt_final_ts)

    # LLM
    @property
    def llm_ttft(self) -> Optional[float]:
        return self._delta_ms(self.llm_first_token_ts, self.llm_request_ts)

    @property
    def llm_generation_time(self) -> Optional[float]:
        return self._delta_ms(self.llm_last_token_ts, self.llm_first_token_ts)

    @property
    def llm_total_latency(self) -> Optional[float]:
        return self._delta_ms(self.llm_last_token_ts, self.llm_request_ts)

    # TTS
    @property
    def tts_ttfa(self) -> Optional[float]:
        return self._delta_ms(self.tts_first_audio_ts, self.tts_request_ts)

    @property
    def tts_synthesis_time(self) -> Optional[float]:
        return self._delta_ms(self.tts_last_audio_ts, self.tts_first_audio_ts)

    @property
    def tts_total_latency(self) -> Optional[float]:
        return self._delta_ms(self.tts_last_audio_ts, self.tts_request_ts)

    # Playback
    @property
    def audio_playback_delay(self) -> Optional[float]:
        return self._delta_ms(self.bot_audio_play_ts, self.tts_first_audio_ts)

    # End-to-end
    @property
    def response_latency(self) -> Optional[float]:
        return self._delta_ms(self.bot_audio_play_ts, self.user_speech_end_ts)

    # -- Per-stage metric snapshots --

    def stt_metrics(self) -> dict[str, Optional[float]]:
        """Metrics available after STT completes."""
        return {
            "speech_capture_delay": self.speech_capture_delay,
            "endpointing_latency": self.endpointing_latency,
            "stt_ttfb": self.stt_ttfb,
            "stt_perceived_ttfb": self.stt_perceived_ttfb,
            "stt_final_latency": self.stt_final_latency,
        }

    def llm_metrics(self) -> dict[str, Optional[float]]:
        """Metrics available after LLM completes."""
        return {
            "orchestrator_delay": self.orchestrator_delay,
            "llm_ttft": self.llm_ttft,
            "llm_generation_time": self.llm_generation_time,
            "llm_total_latency": self.llm_total_latency,
        }

    def tts_metrics(self) -> dict[str, Optional[float]]:
        """Metrics available after TTS completes."""
        return {
            "tts_ttfa": self.tts_ttfa,
            "tts_synthesis_time": self.tts_synthesis_time,
            "tts_total_latency": self.tts_total_latency,
            "audio_playback_delay": self.audio_playback_delay,
            "response_latency": self.response_latency,
        }

    # -- Serialization --

    def timestamps_dict(self) -> dict[str, Optional[float]]:
        """Raw timestamps (monotonic seconds) for the trace."""
        return {
            "user_speech_start_ts": self.user_speech_start_ts,
            "user_perceived_speech_start_ts": self.user_perceived_speech_start_ts,
            "user_speech_end_ts": self.user_speech_end_ts,
            "stt_stream_start_ts": self.stt_stream_start_ts,
            "stt_first_token_ts": self.stt_first_token_ts,
            "stt_final_ts": self.stt_final_ts,
            "llm_request_ts": self.llm_request_ts,
            "llm_first_token_ts": self.llm_first_token_ts,
            "llm_last_token_ts": self.llm_last_token_ts,
            "tts_request_ts": self.tts_request_ts,
            "tts_first_audio_ts": self.tts_first_audio_ts,
            "tts_last_audio_ts": self.tts_last_audio_ts,
            "bot_audio_play_ts": self.bot_audio_play_ts,
        }

    def latency_metrics_dict(self) -> dict[str, Optional[float]]:
        """Computed latency metrics in milliseconds."""
        return {
            # Speech detection
            "speech_capture_delay": self.speech_capture_delay,
            "endpointing_latency": self.endpointing_latency,
            # STT
            "stt_ttfb": self.stt_ttfb,
            "stt_final_latency": self.stt_final_latency,
            "stt_perceived_ttfb": self.stt_perceived_ttfb,
            # Pipeline orchestration
            "orchestrator_delay": self.orchestrator_delay,
            # LLM
            "llm_ttft": self.llm_ttft,
            "llm_generation_time": self.llm_generation_time,
            "llm_total_latency": self.llm_total_latency,
            # TTS
            "tts_ttfa": self.tts_ttfa,
            "tts_synthesis_time": self.tts_synthesis_time,
            "tts_total_latency": self.tts_total_latency,
            # Playback
            "audio_playback_delay": self.audio_playback_delay,
            # End-to-end
            "response_latency": self.response_latency,
        }

    def to_log_dict(self) -> dict[str, Any]:
        """Structured log output for the turn."""
        return {
            "turn_id": self.turn_id,
            "timestamps": self.timestamps_dict(),
            "latency_metrics": self.latency_metrics_dict(),
        }
