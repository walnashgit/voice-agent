from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    """Represents a tool invocation by the LLM."""
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """Response from the LLM."""
    text: str
    tool_call: Optional[ToolCall] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0  # Estimated cost in USD for this request


# Tool definitions for the LLM
PLAY_AUDIO_TOOL = {
    "name": "play_audio",
    "description": "Play an audio track for the user. Use this when the user asks to play music, sounds, or any audio content. If the user does not specify a track or genre, use 'jazz' as the default.",
    "parameters": {
        "type": "object",
        "properties": {
            "track": {
                "type": "string",
                "description": "The name or identifier of the audio track to play (e.g., 'relaxing_piano', 'nature_sounds', 'jazz'). Default to 'jazz' if not specified by the user."
            }
        },
        "required": ["track"]
    }
}


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    async def generate_response(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response to the user's message.

        Args:
            user_message: The current user message/transcript
            conversation_history: Previous messages in the conversation
            system_prompt: Optional system prompt to guide the LLM

        Returns:
            LLMResponse with text, optional tool call, and token counts
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """Clean up any resources."""
        pass
