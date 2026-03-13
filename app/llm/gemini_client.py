import json
from typing import Optional

import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool

from app.llm.base import BaseLLMClient, LLMResponse, ToolCall, PLAY_AUDIO_TOOL
from app.logging import get_logger

logger = get_logger("llm.gemini")

DEFAULT_SYSTEM_PROMPT = """You are a helpful voice assistant. You help users with their requests in a conversational manner.
Keep your responses concise and natural for spoken conversation.
When users ask to play audio, music, or sounds, use the play_audio tool."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini LLM client with tool calling support."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_name = model

        # Configure the API
        genai.configure(api_key=api_key)

        # Define tools for Gemini
        play_audio_func = FunctionDeclaration(
            name=PLAY_AUDIO_TOOL["name"],
            description=PLAY_AUDIO_TOOL["description"],
            parameters=PLAY_AUDIO_TOOL["parameters"]
        )
        self.tools = Tool(function_declarations=[play_audio_func])

        # Create the model
        self.model = genai.GenerativeModel(
            model_name=model,
            tools=[self.tools],
        )

        logger.info(f"Gemini client initialized with model: {model}")

    async def generate_response(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response using Gemini."""
        try:
            # Build conversation content
            contents = []

            # Add conversation history
            if conversation_history:
                for msg in conversation_history:
                    role = "user" if msg["role"] == "user" else "model"
                    contents.append({"role": role, "parts": [msg["content"]]})

            # Add current user message
            contents.append({"role": "user", "parts": [user_message]})

            # Create chat with system instruction
            chat = self.model.start_chat(history=contents[:-1] if len(contents) > 1 else [])

            # Generate response
            response = await chat.send_message_async(
                user_message,
                generation_config={
                    "temperature": 0.7,
                    "max_output_tokens": 256,
                }
            )

            # Parse response
            text = ""
            tool_call = None

            for part in response.parts:
                if hasattr(part, 'text') and part.text:
                    text = part.text
                elif hasattr(part, 'function_call') and part.function_call:
                    fc = part.function_call
                    tool_call = ToolCall(
                        name=fc.name,
                        args=dict(fc.args) if fc.args else {}
                    )
                    logger.info(f"Tool call detected: {fc.name} with args {fc.args}")

            # Get token counts if available
            input_tokens = 0
            output_tokens = 0
            if hasattr(response, 'usage_metadata'):
                input_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                output_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)

            logger.info(f"Gemini response: text='{text[:50]}...' tool={tool_call}")

            return LLMResponse(
                text=text,
                tool_call=tool_call,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except Exception as e:
            logger.error(f"Gemini error: {e}")
            return LLMResponse(
                text=f"I'm sorry, I encountered an error: {str(e)}",
                tool_call=None,
            )

    async def close(self) -> None:
        """Clean up resources."""
        # Gemini SDK doesn't require explicit cleanup
        logger.info("Gemini client closed")
