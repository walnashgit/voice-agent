from app.config import get_settings
from app.llm.base import BaseLLMClient
from app.logging import get_logger

logger = get_logger("llm")


def create_llm_client() -> BaseLLMClient:
    """Factory function to create the appropriate LLM client based on config."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "gemini":
        from app.llm.gemini_client import GeminiLLMClient

        api_key = settings.effective_llm_api_key
        if not api_key:
            raise ValueError("Gemini API key not configured. Set LLM_API_KEY or GEMINI_API_KEY.")

        model = getattr(settings, 'gemini_model', 'gemini-1.5-flash')
        return GeminiLLMClient(api_key=api_key, model=model)

    elif provider == "ollama":
        from app.llm.ollama_client import OllamaLLMClient

        base_url = getattr(settings, 'ollama_base_url', 'http://localhost:11434')
        model = getattr(settings, 'ollama_model', 'llama3.2')
        return OllamaLLMClient(base_url=base_url, model=model)

    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Supported: gemini, ollama")
