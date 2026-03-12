from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    app_name: str = "Voice Agent"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # STT settings (to be configured)
    stt_provider: str = "deepgram"
    stt_api_key: str = ""

    # LLM settings (to be configured)
    llm_provider: str = "anthropic"
    llm_api_key: str = ""

    # TTS settings (to be configured)
    tts_provider: str = "elevenlabs"
    tts_api_key: str = ""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
