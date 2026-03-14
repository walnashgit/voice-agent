from typing import AsyncIterator, Optional

import httpx

from app.tts.base import BaseTTSClient, TTSConfig
from app.config import get_settings
from app.logging import get_logger

logger = get_logger("tts.deepgram")

# Deepgram Aura voice models
DEFAULT_MODEL = "aura2-asteria-en"  # Female voice


class DeepgramTTSClient(BaseTTSClient):
    """Deepgram Aura TTS client with streaming support."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
    ):
        self.api_key = api_key
        self.default_model = model
        self.base_url = "https://api.deepgram.com/v1/speak"
        self.client = httpx.AsyncClient(
            timeout=30.0,
            headers={"Authorization": f"Token {api_key}"}
        )

        logger.info(f"Deepgram TTS client initialized with model: {model}")

    @property
    def audio_format(self) -> str:
        return "mp3"

    @property
    def sample_rate(self) -> int:
        return 24000

    async def synthesize(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> bytes:
        """Synthesize speech and return complete audio."""
        model = config.model if config and config.model != "default" else self.default_model

        url = f"{self.base_url}?model={model}&encoding=mp3"

        try:
            response = await self.client.post(
                url,
                json={"text": text},
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()

            self._last_cost = len(text) * get_settings().deepgram_tts_cost_per_char
            self._turn_cost += self._last_cost
            logger.debug(f"Synthesized {len(text)} chars -> {len(response.content)} bytes, cost=${self._last_cost:.6f}")
            return response.content

        except httpx.HTTPStatusError as e:
            logger.error(f"Deepgram TTS HTTP error: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Deepgram TTS error: {e}")
            raise

    async def stream(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> AsyncIterator[bytes]:
        """Stream synthesized speech as audio chunks."""
        model = config.model if config and config.model != "default" else self.default_model

        url = f"{self.base_url}?model={model}&encoding=mp3"

        self._last_cost = len(text) * get_settings().deepgram_tts_cost_per_char
        self._turn_cost += self._last_cost

        try:
            async with self.client.stream(
                "POST",
                url,
                json={"text": text},
                headers={"Content-Type": "application/json"}
            ) as response:
                response.raise_for_status()

                chunk_count = 0
                async for chunk in response.aiter_bytes(chunk_size=1024):
                    if chunk:
                        chunk_count += 1
                        yield chunk

                logger.info(f"Streamed {len(text)} chars in {chunk_count} chunks, cost=${self._last_cost:.6f}")

        except httpx.HTTPStatusError as e:
            logger.error(f"Deepgram TTS stream HTTP error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.error(f"Deepgram TTS stream error: {e}")
            raise

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.aclose()
        logger.info("Deepgram TTS client closed")
