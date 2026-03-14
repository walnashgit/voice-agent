from enum import Enum
from typing import Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str = "ok"


# WebSocket Message Types
class ClientMessageType(str, Enum):
    START_SESSION = "start_session"
    END_SESSION = "end_session"


class ServerMessageType(str, Enum):
    SESSION_READY = "session_ready"
    PARTIAL_TRANSCRIPT = "partial_transcript"
    FINAL_TRANSCRIPT = "final_transcript"
    PARTIAL_ASSISTANT_MESSAGE = "partial_assistant_message"
    ASSISTANT_MESSAGE = "assistant_message"
    PLAY_AUDIO = "play_audio"
    AUDIO_START = "audio_start"
    AUDIO_END = "audio_end"
    ERROR = "error"


# Client -> Server Messages
class StartSessionMessage(BaseModel):
    type: ClientMessageType = ClientMessageType.START_SESSION
    session_id: Optional[str] = None


class EndSessionMessage(BaseModel):
    type: ClientMessageType = ClientMessageType.END_SESSION


# Server -> Client Messages
class SessionReadyMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.SESSION_READY


class PartialTranscriptMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.PARTIAL_TRANSCRIPT
    text: str


class FinalTranscriptMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.FINAL_TRANSCRIPT
    text: str


class PartialAssistantMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.PARTIAL_ASSISTANT_MESSAGE
    text: str


class AssistantMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.ASSISTANT_MESSAGE
    text: str


class PlayAudioMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.PLAY_AUDIO
    track: str


class AudioStartMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.AUDIO_START
    format: str = "mp3"  # mp3, pcm, etc.
    sample_rate: int = 44100


class AudioEndMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.AUDIO_END


class ErrorMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.ERROR
    stage: str  # "stt", "llm", "tts", "pipeline"
    message: str


class CostBreakdown(BaseModel):
    stt: float
    llm: float
    tts: float
    total: float


class LatencyBreakdown(BaseModel):
    # Speech detection
    speech_capture_delay: float = 0.0
    endpointing_latency: float = 0.0
    # STT
    stt_ttfb: float = 0.0
    stt_final_latency: float = 0.0
    # Pipeline orchestration
    orchestrator_delay: float = 0.0
    # LLM
    llm_ttft: float = 0.0
    llm_generation_time: float = 0.0
    llm_total_latency: float = 0.0
    # TTS
    tts_ttfa: float = 0.0
    tts_synthesis_time: float = 0.0
    tts_total_latency: float = 0.0
    # Playback
    audio_playback_delay: float = 0.0
    # End-to-end
    response_latency: float = 0.0


class MetricsResponse(BaseModel):
    active_sessions: int
    total_turns: int
    avg_latency_ms: float
    latency: LatencyBreakdown
    cost: CostBreakdown
