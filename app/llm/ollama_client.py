import json
from typing import Optional

import httpx

from app.llm.base import BaseLLMClient, LLMResponse, ToolCall, PLAY_AUDIO_TOOL
from app.logging import get_logger

logger = get_logger("llm.ollama")

DEFAULT_SYSTEM_PROMPT = """You are a helpful voice assistant. You help users with their requests in a conversational manner.
Keep your responses concise and natural for spoken conversation.

When users ask to play audio, music, or sounds, you MUST respond with a JSON tool call in this exact format:
{"tool": "play_audio", "args": {"track": "track_name"}}

If the user does not specify a track or genre, use "jazz" as the default.

For example:
- User: "Play some relaxing music" -> {"tool": "play_audio", "args": {"track": "relaxing_music"}}
- User: "Play jazz" -> {"tool": "play_audio", "args": {"track": "jazz"}}
- User: "Play some music" -> {"tool": "play_audio", "args": {"track": "jazz"}}
- User: "Play something" -> {"tool": "play_audio", "args": {"track": "jazz"}}

If not playing audio, respond naturally without JSON."""


class OllamaLLMClient(BaseLLMClient):
    """Ollama LLM client for local models."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.AsyncClient(timeout=30.0)

        logger.info(f"Ollama client initialized: {base_url} with model {model}")

    async def generate_response(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response using Ollama."""
        try:
            # Build messages
            messages = []

            # Add system prompt
            messages.append({
                "role": "system",
                "content": system_prompt or DEFAULT_SYSTEM_PROMPT
            })

            # Add conversation history
            if conversation_history:
                for msg in conversation_history:
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })

            # Add current user message
            messages.append({
                "role": "user",
                "content": user_message
            })

            # Make request to Ollama
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 256,
                    }
                }
            )
            response.raise_for_status()

            data = response.json()
            content = data.get("message", {}).get("content", "")

            # Parse for tool calls (Ollama doesn't have native tool support, so we parse JSON)
            tool_call = self._extract_tool_call(content)

            # If tool call found, extract the text part
            text = content
            if tool_call:
                # Remove the JSON from the response text
                text = self._clean_response_text(content)

            # Estimate tokens (Ollama provides this in newer versions)
            input_tokens = data.get("prompt_eval_count", 0)
            output_tokens = data.get("eval_count", 0)

            logger.info(f"Ollama response: text='{text[:50] if text else ''}' tool={tool_call}")

            return LLMResponse(
                text=text,
                tool_call=tool_call,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e}")
            return LLMResponse(
                text="I'm sorry, I couldn't connect to the local LLM.",
                tool_call=None,
            )
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return LLMResponse(
                text=f"I'm sorry, I encountered an error: {str(e)}",
                tool_call=None,
            )

    def _extract_tool_call(self, content: str) -> Optional[ToolCall]:
        """Extract tool call from response content."""
        try:
            # Look for JSON in the response
            import re
            json_match = re.search(r'\{[^{}]*"tool"[^{}]*\}', content)
            if json_match:
                parsed = json.loads(json_match.group())
                if parsed.get("tool") == "play_audio":
                    return ToolCall(
                        name="play_audio",
                        args=parsed.get("args", {})
                    )
        except (json.JSONDecodeError, KeyError):
            pass
        return None

    def _clean_response_text(self, content: str) -> str:
        """Remove JSON tool call from response text."""
        import re
        # Remove the JSON part
        cleaned = re.sub(r'\{[^{}]*"tool"[^{}]*\}', '', content)
        return cleaned.strip()

    async def close(self) -> None:
        """Clean up resources."""
        await self.client.aclose()
        logger.info("Ollama client closed")
