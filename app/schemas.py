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
    PARTIAL_TRANSCRIPT = "partial_transcript"
    FINAL_TRANSCRIPT = "final_transcript"
    ASSISTANT_MESSAGE = "assistant_message"
    PLAY_AUDIO = "play_audio"
    AUDIO_START = "audio_start"
    AUDIO_END = "audio_end"


# Client -> Server Messages
class StartSessionMessage(BaseModel):
    type: ClientMessageType = ClientMessageType.START_SESSION
    session_id: Optional[str] = None


class EndSessionMessage(BaseModel):
    type: ClientMessageType = ClientMessageType.END_SESSION


# Server -> Client Messages
class PartialTranscriptMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.PARTIAL_TRANSCRIPT
    text: str


class FinalTranscriptMessage(BaseModel):
    type: ServerMessageType = ServerMessageType.FINAL_TRANSCRIPT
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


class CostBreakdown(BaseModel):
    stt: float
    llm: float
    tts: float


class MetricsResponse(BaseModel):
    active_sessions: int
    total_turns: int
    avg_latency_ms: float
    cost: CostBreakdown
