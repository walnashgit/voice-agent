from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Voice Agent"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # STT settings
    stt_provider: str = "deepgram"  # deepgram, assemblyai
    stt_api_key: str = ""  # Or use DEEPGRAM_API_KEY env var
    deepgram_api_key: str = ""  # Alternative env var name

    # LLM settings
    llm_provider: str = "anthropic"
    llm_api_key: str = ""
    anthropic_api_key: str = ""  # Alternative env var name

    # TTS settings
    tts_provider: str = "elevenlabs"
    tts_api_key: str = ""
    elevenlabs_api_key: str = ""  # Alternative env var name

    @property
    def effective_stt_api_key(self) -> str:
        return self.stt_api_key or self.deepgram_api_key

    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or self.anthropic_api_key

    @property
    def effective_tts_api_key(self) -> str:
        return self.tts_api_key or self.elevenlabs_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
