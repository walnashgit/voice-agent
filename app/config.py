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
    llm_provider: str = "gemini"  # gemini, ollama
    llm_api_key: str = ""
    gemini_api_key: str = ""  # Alternative env var name
    gemini_model: str = "gemini-1.5-flash"

    # Ollama settings (for local LLM)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # TTS settings
    tts_provider: str = "elevenlabs"
    tts_api_key: str = ""
    elevenlabs_api_key: str = ""  # Alternative env var name

    @property
    def effective_stt_api_key(self) -> str:
        return self.stt_api_key or self.deepgram_api_key

    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or self.gemini_api_key

    @property
    def effective_tts_api_key(self) -> str:
        return self.tts_api_key or self.elevenlabs_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
