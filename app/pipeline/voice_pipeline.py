import asyncio
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable

from fastapi import WebSocket

from app.logging import get_logger
from app.session.session_state import SessionState
from app.stt.base import BaseSTTClient
from app.stt.stt_client import create_stt_client
from app.llm.base import BaseLLMClient
from app.llm.llm_client import create_llm_client
from app.tts.base import BaseTTSClient
from app.tts.tts_client import create_tts_client
from app.tools import ToolRouter, PlayAudioTool
from app.schemas import (
    PartialTranscriptMessage,
    FinalTranscriptMessage,
    AssistantMessage,
    PlayAudioMessage,
    AudioStartMessage,
    AudioEndMessage,
)

logger = get_logger("pipeline")


SendTextCallback = Callable[[str], Awaitable[None]]
SendBytesCallback = Callable[[bytes], Awaitable[None]]


@dataclass
class TurnDetector:
    """Buffers transcripts and detects complete turns."""
    on_turn_complete: Callable[[str], Awaitable[None]]
    _buffer: list[str] = field(default_factory=list)

    def add_final_transcript(self, text: str) -> None:
        if text.strip():
            self._buffer.append(text.strip())

    async def end_turn(self) -> Optional[str]:
        if self._buffer:
            complete_utterance = " ".join(self._buffer)
            self._buffer.clear()
            await self.on_turn_complete(complete_utterance)
            return complete_utterance
        return None

    def clear(self) -> None:
        self._buffer.clear()


class VoicePipeline:
    """Orchestrates the voice pipeline: STT → Turn Detection → LLM → Tools → TTS.

    Coordinates all components using asyncio tasks and provides a clean
    lifecycle (start/stop) for the websocket handler.
    """

    def __init__(self, session: SessionState, websocket: WebSocket) -> None:
        self._session = session
        self._websocket = websocket

        self._stt_client: Optional[BaseSTTClient] = None
        self._llm_client: Optional[BaseLLMClient] = None
        self._tts_client: Optional[BaseTTSClient] = None
        self._tool_router: Optional[ToolRouter] = None
        self._turn_detector: Optional[TurnDetector] = None

        self._transcript_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    # -- WebSocket send helpers --

    async def _send_json(self, message) -> None:
        await self._websocket.send_text(message.model_dump_json())

    async def _send_bytes(self, data: bytes) -> None:
        await self._websocket.send_bytes(data)

    # -- Lifecycle --

    async def start(self) -> None:
        """Initialize all pipeline components and start the transcript listener."""
        sid = self._session.session_id

        # STT
        self._stt_client = create_stt_client()
        await self._stt_client.start_stream()
        logger.info(f"[{sid}] STT client started")

        # LLM
        self._llm_client = create_llm_client()
        logger.info(f"[{sid}] LLM client initialized")

        # Tool Router
        self._tool_router = ToolRouter()
        self._tool_router.register(
            PlayAudioTool(send_callback=self._handle_play_audio)
        )
        logger.info(f"[{sid}] Tool router initialized: {self._tool_router.available_tools}")

        # TTS
        try:
            self._tts_client = create_tts_client()
            logger.info(f"[{sid}] TTS client initialized")
        except Exception as e:
            logger.warning(f"[{sid}] TTS not available: {e}")
            self._tts_client = None

        # Turn Detector
        self._turn_detector = TurnDetector(on_turn_complete=self._on_turn_complete)

        # Start transcript listener
        self._stop_event.clear()
        self._transcript_task = asyncio.create_task(self._transcript_listener())
        self._running = True
        logger.info(f"[{sid}] Voice pipeline started")

    async def stop(self) -> None:
        """Shut down all pipeline components gracefully."""
        sid = self._session.session_id
        self._running = False
        self._stop_event.set()

        # Close STT and drain transcript task
        if self._stt_client:
            await self._stt_client.close()
            self._stt_client = None

        if self._transcript_task:
            try:
                await asyncio.wait_for(self._transcript_task, timeout=2.0)
            except asyncio.TimeoutError:
                logger.warning(f"[{sid}] Transcript task timeout, cancelling")
                self._transcript_task.cancel()
            self._transcript_task = None

        if self._llm_client:
            await self._llm_client.close()
            self._llm_client = None

        if self._tts_client:
            await self._tts_client.close()
            self._tts_client = None

        if self._turn_detector:
            self._turn_detector.clear()
            self._turn_detector = None

        self._tool_router = None
        logger.info(f"[{sid}] Voice pipeline stopped, turns: {self._session.turn_count}")

    # -- Audio input --

    async def send_audio(self, audio_chunk: bytes) -> None:
        """Forward an audio chunk to the STT client."""
        if self._running and self._stt_client:
            await self._stt_client.send_audio(audio_chunk)

    # -- Internal: transcript listener --

    async def _transcript_listener(self) -> None:
        """Background task: listens for STT transcripts and feeds the turn detector."""
        sid = self._session.session_id
        try:
            async for result in self._stt_client.receive_transcripts():
                if self._stop_event.is_set():
                    break

                if result.is_final:
                    self._turn_detector.add_final_transcript(result.text)
                    logger.info(f"[{sid}] Final transcript: {result.text}")
                    await self._send_json(FinalTranscriptMessage(text=result.text))
                else:
                    await self._send_json(PartialTranscriptMessage(text=result.text))

                if result.speech_final:
                    logger.info(f"[{sid}] Turn complete (speech_final)")
                    self._session.increment_turn()
                    await self._turn_detector.end_turn()

        except Exception as e:
            logger.error(f"[{sid}] Transcript listener error: {e}")

    # -- Internal: turn processing (LLM → Tools → TTS) --

    async def _on_turn_complete(self, utterance: str) -> None:
        """Called when a complete user turn is detected. Runs LLM → Tools → TTS."""
        sid = self._session.session_id
        self._session.add_message("user", utterance)

        if not self._llm_client:
            return

        try:
            logger.info(f"[{sid}] Sending to LLM: {utterance}")
            response = await self._llm_client.generate_response(
                user_message=utterance,
                conversation_history=self._session.conversation_history[:-1],
            )

            # Execute tool call if present
            if response.tool_call and self._tool_router:
                logger.info(f"[{sid}] Tool call: {response.tool_call.name}")
                result = await self._tool_router.execute(response.tool_call)
                logger.info(f"[{sid}] Tool result: {result.success} - {result.message}")

            # Send assistant text + TTS audio
            if response.text:
                self._session.add_message("assistant", response.text)
                await self._send_json(AssistantMessage(text=response.text))
                logger.info(f"[{sid}] Assistant: {response.text}")

                await self._stream_tts(response.text)

        except Exception as e:
            logger.error(f"[{sid}] LLM error: {e}")
            await self._send_json(
                AssistantMessage(text="I'm sorry, I encountered an error processing your request.")
            )

    async def _stream_tts(self, text: str) -> None:
        """Stream TTS audio to the client."""
        if not self._tts_client:
            return

        sid = self._session.session_id
        try:
            logger.info(f"[{sid}] Starting TTS for: {text[:50]}...")
            await self._send_json(
                AudioStartMessage(
                    format=self._tts_client.audio_format,
                    sample_rate=self._tts_client.sample_rate,
                )
            )
            chunk_count = 0
            async for audio_chunk in self._tts_client.stream(text):
                await self._send_bytes(audio_chunk)
                chunk_count += 1
            await self._send_json(AudioEndMessage())
            logger.info(f"[{sid}] TTS complete: {chunk_count} chunks sent")
        except Exception as e:
            logger.error(f"[{sid}] TTS error: {e}")
            await self._send_json(AudioEndMessage())

    async def _handle_play_audio(self, track: str) -> None:
        """Callback for the play_audio tool."""
        await self._send_json(PlayAudioMessage(track=track))
