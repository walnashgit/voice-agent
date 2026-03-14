import json
from typing import AsyncIterator, Optional

from google import genai
from google.genai import types

from app.llm.base import BaseLLMClient, LLMResponse, LLMStreamChunk, ToolCall, PLAY_AUDIO_TOOL
from app.config import get_settings
from app.logging import get_logger

logger = get_logger("llm.gemini")

DEFAULT_SYSTEM_PROMPT = """You are a helpful voice assistant. You help users with their requests in a conversational manner.
Keep your responses concise and natural for spoken conversation.
When users ask to play audio, music, or sounds, use the play_audio tool."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini LLM client with tool calling and streaming support."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_name = model

        # Create the client
        self.client = genai.Client(api_key=api_key)

        # Define tools for Gemini
        play_audio_func = types.FunctionDeclaration(
            name=PLAY_AUDIO_TOOL["name"],
            description=PLAY_AUDIO_TOOL["description"],
            parameters=PLAY_AUDIO_TOOL["parameters"],
        )
        self.tools = [types.Tool(function_declarations=[play_audio_func])]

        # Shared config
        self._config = types.GenerateContentConfig(
            system_instruction=DEFAULT_SYSTEM_PROMPT,
            tools=self.tools,
            temperature=0.7,
            max_output_tokens=256,
        )

        logger.info(f"Gemini client initialized with model: {model}")

    def _build_contents(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> list[types.Content]:
        """Build the contents list from history + current message."""
        contents = []
        if conversation_history:
            for msg in conversation_history:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
        return contents

    def _get_config(self, system_prompt: str | None = None) -> types.GenerateContentConfig:
        """Return config, optionally overriding the system prompt."""
        if system_prompt:
            return types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=self.tools,
                temperature=0.7,
                max_output_tokens=256,
            )
        return self._config

    async def generate_response(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response using Gemini (non-streaming)."""
        try:
            contents = self._build_contents(user_message, conversation_history)

            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=self._get_config(system_prompt),
            )

            text = ""
            tool_call = None
            for part in response.candidates[0].content.parts:
                if hasattr(part, "text") and part.text:
                    text = part.text
                elif hasattr(part, "function_call") and part.function_call:
                    fc = part.function_call
                    tool_call = ToolCall(
                        name=fc.name,
                        args=dict(fc.args) if fc.args else {},
                    )
                    logger.info(f"Tool call detected: {fc.name} with args {fc.args}")

            input_tokens = 0
            output_tokens = 0
            if hasattr(response, "usage_metadata"):
                input_tokens = getattr(response.usage_metadata, "prompt_token_count", 0)
                output_tokens = getattr(response.usage_metadata, "candidates_token_count", 0)

            settings = get_settings()
            cost = (
                input_tokens * settings.llm_input_cost_per_token
                + output_tokens * settings.llm_output_cost_per_token
            )

            logger.info(f"Gemini response: text='{text[:50]}...' tool={tool_call} tokens={input_tokens}+{output_tokens} cost=${cost:.6f}")

            return LLMResponse(
                text=text,
                tool_call=tool_call,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
            )

        except Exception as e:
            logger.error(f"Gemini error: {e}")
            raise

    async def generate_response_stream(
        self,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream response chunks from Gemini.

        Yields text chunks as they arrive. Tool calls are yielded
        immediately when detected. The final chunk has is_final=True
        with token counts and cost.
        """
        try:
            contents = self._build_contents(user_message, conversation_history)

            stream = await self.client.aio.models.generate_content_stream(
                model=self.model_name,
                contents=contents,
                config=self._get_config(system_prompt),
            )

            tool_call = None
            input_tokens = 0
            output_tokens = 0

            async for chunk in stream:
                # Extract usage metadata (updated with each chunk, final chunk has totals)
                if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                    input_tokens = getattr(chunk.usage_metadata, "prompt_token_count", 0) or input_tokens
                    output_tokens = getattr(chunk.usage_metadata, "candidates_token_count", 0) or output_tokens

                if not chunk.candidates:
                    continue

                for part in chunk.candidates[0].content.parts:
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_call = ToolCall(
                            name=fc.name,
                            args=dict(fc.args) if fc.args else {},
                        )
                        logger.info(f"Stream tool call: {fc.name} with args {fc.args}")
                        yield LLMStreamChunk(tool_call=tool_call)
                    elif hasattr(part, "text") and part.text:
                        yield LLMStreamChunk(text=part.text)

            # Emit final chunk with metadata
            settings = get_settings()
            cost = (
                input_tokens * settings.llm_input_cost_per_token
                + output_tokens * settings.llm_output_cost_per_token
            )

            logger.info(f"Gemini stream complete: tokens={input_tokens}+{output_tokens} cost=${cost:.6f}")

            yield LLMStreamChunk(
                is_final=True,
                tool_call=tool_call,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
            )

        except Exception as e:
            logger.error(f"Gemini stream error: {e}")
            raise

    async def close(self) -> None:
        """Clean up resources."""
        logger.info("Gemini client closed")
