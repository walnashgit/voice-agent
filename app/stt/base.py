import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional


@dataclass
class TranscriptResult:
    text: str
    is_final: bool
    confidence: Optional[float] = None
    speech_final: bool = False  # End of speech detected
    speech_started: bool = False  # VAD detected speech onset
    received_ts: float = field(default_factory=time.monotonic)  # When the STT provider emitted this result


class BaseSTTClient(ABC):
    """Base interface for STT clients. Implement this to add new providers."""

    @property
    def estimated_cost(self) -> float:
        """Estimated cost (USD) of audio processed so far."""
        return 0.0

    @abstractmethod
    async def start_stream(self) -> None:
        """Initialize the streaming connection."""
        pass

    @abstractmethod
    async def send_audio(self, audio_chunk: bytes) -> None:
        """Send an audio chunk to the STT service."""
        pass

    @abstractmethod
    async def receive_transcripts(self) -> AsyncIterator[TranscriptResult]:
        """Yield transcript results as they arrive."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the streaming connection."""
        pass
