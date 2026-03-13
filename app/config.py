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
    gemini_model: str = "gemini-3.1-flash-lite-preview" #"gemini-2.5-flash"

    # Ollama settings (for local LLM)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # TTS settings
    tts_provider: str = "elevenlabs"  # elevenlabs, google, deepgram
    tts_api_key: str = ""
    elevenlabs_api_key: str = ""  # Alternative env var name
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
    elevenlabs_model: str = "eleven_turbo_v2_5"

    # Google TTS settings
    google_tts_voice: str = "en-US-Neural2-F"
    google_tts_language: str = "en-US"

    # Deepgram TTS settings
    deepgram_tts_model: str = "aura-2-asteria-en"

    # ── Pricing (USD) ──
    # STT: Deepgram Nova-2 pay-as-you-go rate per minute of audio
    stt_cost_per_minute: float = 0.0077

    # LLM: per-token rates (defaults for gemini-3.1-flash-lite-preview)
    llm_input_cost_per_token: float = 0.00000025   # $0.25 per 1M input tokens
    llm_output_cost_per_token: float = 0.0000015    # $1.5 per 1M output tokens

    # TTS: per-character rates
    elevenlabs_cost_per_char: float = 0.00003    # ~$30 per 1M chars (Turbo v2.5)
    google_tts_cost_per_char: float = 0.000016   # $16 per 1M chars (Neural2)
    deepgram_tts_cost_per_char: float = 0.000030 # $30 per 1M chars (Aura2)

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
