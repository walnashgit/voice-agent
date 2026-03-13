from app.config import get_settings
from app.tts.base import BaseTTSClient
from app.logging import get_logger

logger = get_logger("tts")


def create_tts_client() -> BaseTTSClient:
    """Factory function to create the appropriate TTS client based on config."""
    settings = get_settings()
    provider = settings.tts_provider.lower()

    if provider == "elevenlabs":
        from app.tts.elevenlabs_client import ElevenLabsTTSClient

        api_key = settings.effective_tts_api_key
        if not api_key:
            raise ValueError("ElevenLabs API key not configured. Set TTS_API_KEY or ELEVENLABS_API_KEY.")

        return ElevenLabsTTSClient(
            api_key=api_key,
            voice_id=settings.elevenlabs_voice_id,
            model=settings.elevenlabs_model,
        )

    elif provider == "google":
        from app.tts.google_client import GoogleTTSClient

        return GoogleTTSClient(
            voice_name=settings.google_tts_voice,
            language_code=settings.google_tts_language,
        )

    elif provider == "deepgram":
        from app.tts.deepgram_tts_client import DeepgramTTSClient

        # Reuse the STT API key for Deepgram TTS
        api_key = settings.effective_tts_api_key or settings.effective_stt_api_key
        if not api_key:
            raise ValueError("Deepgram API key not configured. Set TTS_API_KEY or DEEPGRAM_API_KEY.")

        return DeepgramTTSClient(
            api_key=api_key,
            model=settings.deepgram_tts_model,
        )

    else:
        raise ValueError(f"Unknown TTS provider: {provider}. Supported: elevenlabs, google, deepgram")
