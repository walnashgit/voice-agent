from typing import AsyncIterator, Optional

import httpx

from app.tts.base import BaseTTSClient, TTSConfig
from app.config import get_settings
from app.logging import get_logger

logger = get_logger("tts.elevenlabs")

# Default voice IDs from ElevenLabs
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel - default female voice


class ElevenLabsTTSClient(BaseTTSClient):
    """ElevenLabs TTS client with streaming support."""

    def __init__(
        self,
        api_key: str,
        voice_id: str = DEFAULT_VOICE_ID,
        model: str = "eleven_turbo_v2_5",
    ):
        self.api_key = api_key
        self.default_voice_id = voice_id
        self.default_model = model
        self.base_url = "https://api.elevenlabs.io/v1"
        self.client = httpx.AsyncClient(
            timeout=30.0,
            headers={"xi-api-key": api_key}
        )

        logger.info(f"ElevenLabs client initialized with voice: {voice_id}, model: {model}")

    @property
    def audio_format(self) -> str:
        return "mp3"

    @property
    def sample_rate(self) -> int:
        return 44100

    async def synthesize(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> bytes:
        """Synthesize speech and return complete audio."""
        voice_id = config.voice_id if config and config.voice_id != "default" else self.default_voice_id
        model = config.model if config and config.model != "default" else self.default_model

        url = f"{self.base_url}/text-to-speech/{voice_id}"

        payload = {
            "text": text,
            "model_id": model,
            "voice_settings": {
                "stability": config.stability if config else 0.5,
                "similarity_boost": config.similarity_boost if config else 0.75,
            }
        }

        try:
            response = await self.client.post(
                url,
                json=payload,
                headers={"Accept": "audio/mpeg"}
            )
            response.raise_for_status()

            self._last_cost = len(text) * get_settings().elevenlabs_cost_per_char
            self._turn_cost += self._last_cost
            logger.info(f"Synthesized {len(text)} chars -> {len(response.content)} bytes, cost=${self._last_cost:.6f}")
            return response.content

        except httpx.HTTPStatusError as e:
            logger.error(f"ElevenLabs HTTP error: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"ElevenLabs error: {e}")
            raise

    async def stream(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> AsyncIterator[bytes]:
        """Stream synthesized speech as audio chunks."""
        voice_id = config.voice_id if config and config.voice_id != "default" else self.default_voice_id
        model = config.model if config and config.model != "default" else self.default_model

        url = f"{self.base_url}/text-to-speech/{voice_id}/stream"

        payload = {
            "text": text,
            "model_id": model,
            "voice_settings": {
                "stability": config.stability if config else 0.5,
                "similarity_boost": config.similarity_boost if config else 0.75,
            }
        }

        self._last_cost = len(text) * get_settings().elevenlabs_cost_per_char
        self._turn_cost += self._last_cost

        try:
            async with self.client.stream(
                "POST",
                url,
                json=payload,
                headers={"Accept": "audio/mpeg"}
            ) as response:
                response.raise_for_status()

                chunk_count = 0
                async for chunk in response.aiter_bytes(chunk_size=1024):
                    if chunk:
                        chunk_count += 1
                        yield chunk

                logger.info(f"Streamed {len(text)} chars in {chunk_count} chunks, cost=${self._last_cost:.6f}")

        except httpx.HTTPStatusError as e:
            logger.error(f"ElevenLabs stream HTTP error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.error(f"ElevenLabs stream error: {e}")
            raise

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.aclose()
        logger.info("ElevenLabs client closed")
