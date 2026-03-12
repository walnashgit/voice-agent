from app.stt.base import BaseSTTClient
from app.stt.deepgram_client import DeepgramSTTClient
from app.config import get_settings

settings = get_settings()


def create_stt_client() -> BaseSTTClient:
    """Factory function to create the configured STT client."""
    provider = settings.stt_provider.lower()

    if provider == "deepgram":
        api_key = settings.effective_stt_api_key
        if not api_key:
            raise ValueError("STT_API_KEY or DEEPGRAM_API_KEY not configured")
        return DeepgramSTTClient(api_key=api_key)
    # Future: Add AssemblyAI support here
    # elif provider == "assemblyai":
    #     return AssemblyAISTTClient(api_key=settings.stt_api_key)
    else:
        raise ValueError(f"Unknown STT provider: {provider}")
