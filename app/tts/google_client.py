from typing import AsyncIterator, Optional

from google.cloud import texttospeech_v1 as texttospeech

from app.tts.base import BaseTTSClient, TTSConfig
from app.config import get_settings
from app.logging import get_logger

logger = get_logger("tts.google")


class GoogleTTSClient(BaseTTSClient):
    """Google Cloud Text-to-Speech client."""

    def __init__(
        self,
        voice_name: str = "en-US-Neural2-F",
        language_code: str = "en-US",
    ):
        self.voice_name = voice_name
        self.language_code = language_code
        self.client = texttospeech.TextToSpeechAsyncClient()

        logger.info(f"Google TTS client initialized with voice: {voice_name}")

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
        voice_name = config.voice_id if config and config.voice_id != "default" else self.voice_name

        synthesis_input = texttospeech.SynthesisInput(text=text)

        voice = texttospeech.VoiceSelectionParams(
            language_code=self.language_code,
            name=voice_name,
        )

        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3,
            speaking_rate=config.speed if config else 1.0,
        )

        try:
            response = await self.client.synthesize_speech(
                input=synthesis_input,
                voice=voice,
                audio_config=audio_config,
            )

            self._last_cost = len(text) * get_settings().google_tts_cost_per_char
            self._turn_cost += self._last_cost
            logger.info(f"Synthesized {len(text)} chars -> {len(response.audio_content)} bytes, cost=${self._last_cost:.6f}")
            return response.audio_content

        except Exception as e:
            logger.error(f"Google TTS error: {e}")
            raise

    async def stream(
        self,
        text: str,
        config: Optional[TTSConfig] = None,
    ) -> AsyncIterator[bytes]:
        """Stream synthesized speech.

        Note: Google Cloud TTS doesn't support true streaming,
        so we synthesize and yield in chunks.
        """
        audio_data = await self.synthesize(text, config)

        # Yield in chunks to simulate streaming
        chunk_size = 4096
        for i in range(0, len(audio_data), chunk_size):
            yield audio_data[i:i + chunk_size]

    async def close(self) -> None:
        """Clean up resources."""
        # Google client handles cleanup automatically
        logger.info("Google TTS client closed")
