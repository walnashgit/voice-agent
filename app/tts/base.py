from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Optional


@dataclass
class TTSConfig:
    """Configuration for TTS generation."""
    voice_id: str = "default"
    model: str = "default"
    speed: float = 1.0
    stability: float = 0.5  # ElevenLabs specific
    similarity_boost: float = 0.75  # ElevenLabs specific


class BaseTTSClient(ABC):
    """Abstract base class for TTS clients."""

    _last_cost: float = 0.0
    _turn_cost: float = 0.0

    @property
    def last_cost(self) -> float:
        """Cost (USD) of the most recent synthesize/stream call."""
        return self._last_cost

    @property
    def turn_cost(self) -> float:
        """Accumulated cost (USD) for the current turn. Resets on read."""
        cost = self._turn_cost
        self._turn_cost = 0.0
        return cost

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> bytes:
        """Synthesize speech from text and return complete audio.

        Args:
            text: The text to synthesize
            config: Optional TTS configuration

        Returns:
            Complete audio data as bytes
        """
        pass

    @abstractmethod
    async def stream(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> AsyncIterator[bytes]:
        """Stream synthesized speech as audio chunks.

        Args:
            text: The text to synthesize
            config: Optional TTS configuration

        Yields:
            Audio chunks as bytes
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """Clean up any resources."""
        pass

    @property
    @abstractmethod
    def audio_format(self) -> str:
        """The audio format produced (e.g., 'mp3', 'pcm', 'wav')."""
        pass

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """The sample rate of the audio produced."""
        pass
