import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Optional, Callable, Awaitable

from fastapi import WebSocket, WebSocketDisconnect

from app.logging import get_logger
from app.session.session_manager import session_manager
from app.session.session_state import SessionState
from app.schemas import (
    ClientMessageType,
    PartialTranscriptMessage,
    FinalTranscriptMessage,
    AssistantMessage,
    PlayAudioMessage,
    AudioStartMessage,
    AudioEndMessage,
)
from app.stt.base import BaseSTTClient
from app.stt.stt_client import create_stt_client
from app.llm.base import BaseLLMClient
from app.llm.llm_client import create_llm_client
from app.tools import ToolRouter, PlayAudioTool
from app.tts.base import BaseTTSClient
from app.tts.tts_client import create_tts_client

logger = get_logger("websocket")


@dataclass
class TurnDetector:
    """Buffers transcripts and detects complete turns."""
    on_turn_complete: Callable[[str], Awaitable[None]]
    _buffer: list[str] = field(default_factory=list)

    def add_final_transcript(self, text: str) -> None:
        """Add a final transcript segment to the buffer."""
        if text.strip():
            self._buffer.append(text.strip())

    async def end_turn(self) -> Optional[str]:
        """Called when speech_final is detected. Returns the complete utterance."""
        if self._buffer:
            complete_utterance = " ".join(self._buffer)
            self._buffer.clear()
            await self.on_turn_complete(complete_utterance)
            return complete_utterance
        return None

    def clear(self) -> None:
        """Clear the buffer."""
        self._buffer.clear()


async def send_partial_transcript(websocket: WebSocket, text: str) -> None:
    message = PartialTranscriptMessage(text=text)
    await websocket.send_text(message.model_dump_json())


async def send_final_transcript(websocket: WebSocket, text: str) -> None:
    message = FinalTranscriptMessage(text=text)
    await websocket.send_text(message.model_dump_json())


async def send_assistant_message(websocket: WebSocket, text: str) -> None:
    message = AssistantMessage(text=text)
    await websocket.send_text(message.model_dump_json())


async def send_play_audio(websocket: WebSocket, track: str) -> None:
    message = PlayAudioMessage(track=track)
    await websocket.send_text(message.model_dump_json())


async def send_audio_chunk(websocket: WebSocket, audio_data: bytes) -> None:
    await websocket.send_bytes(audio_data)


async def send_audio_start(websocket: WebSocket, format: str = "mp3", sample_rate: int = 44100) -> None:
    message = AudioStartMessage(format=format, sample_rate=sample_rate)
    await websocket.send_text(message.model_dump_json())


async def send_audio_end(websocket: WebSocket) -> None:
    message = AudioEndMessage()
    await websocket.send_text(message.model_dump_json())


def parse_client_message(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"type": "unknown", "raw": text}


async def transcript_listener(
    websocket: WebSocket,
    stt_client: BaseSTTClient,
    session: SessionState,
    turn_detector: TurnDetector,
    stop_event: asyncio.Event,
) -> None:
    """Background task to listen for transcripts and detect turns."""
    try:
        async for result in stt_client.receive_transcripts():
            if stop_event.is_set():
                break

            if result.is_final:
                # Add to turn buffer and send to client
                turn_detector.add_final_transcript(result.text)
                logger.info(f"[{session.session_id}] Final transcript: {result.text}")
                await send_final_transcript(websocket, result.text)
            else:
                # Send partial to client (not buffered)
                await send_partial_transcript(websocket, result.text)

            # Check if turn is complete (user stopped speaking)
            if result.speech_final:
                logger.info(f"[{session.session_id}] Turn complete (speech_final detected)")
                session.increment_turn()
                complete_utterance = await turn_detector.end_turn()
                if complete_utterance:
                    logger.info(f"[{session.session_id}] Complete utterance: {complete_utterance}")

    except Exception as e:
        logger.error(f"[{session.session_id}] Transcript listener error: {e}")


async def handle_websocket(websocket: WebSocket) -> None:
    await websocket.accept()

    # Create session on connect
    session = session_manager.create_session()
    logger.info(f"WebSocket connected, session: {session.session_id}, active: {session_manager.active_sessions()}")

    stt_client: Optional[BaseSTTClient] = None
    llm_client: Optional[BaseLLMClient] = None
    tts_client: Optional[BaseTTSClient] = None
    tool_router: Optional[ToolRouter] = None
    transcript_task: Optional[asyncio.Task] = None
    turn_detector: Optional[TurnDetector] = None
    stop_event = asyncio.Event()
    session_started = False

    # Create a bound callback for sending play_audio messages
    async def _send_play_audio(track: str) -> None:
        await send_play_audio(websocket, track)

    async def on_turn_complete(utterance: str) -> None:
        """Callback when a complete turn is detected."""
        nonlocal llm_client, tool_router, tts_client

        # Add user message to conversation history
        session.add_message("user", utterance)

        # Process with LLM
        if llm_client:
            try:
                logger.info(f"[{session.session_id}] Sending to LLM: {utterance}")

                response = await llm_client.generate_response(
                    user_message=utterance,
                    conversation_history=session.conversation_history[:-1],  # Exclude current message
                )

                # Handle tool call if present
                if response.tool_call and tool_router:
                    logger.info(f"[{session.session_id}] Tool call: {response.tool_call.name}")
                    result = await tool_router.execute(response.tool_call)
                    logger.info(f"[{session.session_id}] Tool result: {result.success} - {result.message}")

                # Send assistant's text response and TTS audio
                if response.text:
                    session.add_message("assistant", response.text)
                    await send_assistant_message(websocket, response.text)
                    logger.info(f"[{session.session_id}] Assistant: {response.text}")

                    # Stream TTS audio to client
                    if tts_client:
                        try:
                            logger.info(f"[{session.session_id}] Starting TTS for: {response.text[:50]}...")
                            # Signal audio stream start with format info
                            await send_audio_start(
                                websocket,
                                format=tts_client.audio_format,
                                sample_rate=tts_client.sample_rate
                            )
                            chunk_count = 0
                            async for audio_chunk in tts_client.stream(response.text):
                                await send_audio_chunk(websocket, audio_chunk)
                                chunk_count += 1
                            # Signal audio stream end
                            await send_audio_end(websocket)
                            logger.info(f"[{session.session_id}] TTS complete: {chunk_count} chunks sent")
                        except Exception as e:
                            logger.error(f"[{session.session_id}] TTS error: {e}")
                            # Send audio_end even on error to reset client state
                            await send_audio_end(websocket)

            except Exception as e:
                logger.error(f"[{session.session_id}] LLM error: {e}")
                await send_assistant_message(websocket, "I'm sorry, I encountered an error processing your request.")

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if "text" in message:
                parsed = parse_client_message(message["text"])
                msg_type = parsed.get("type")

                if msg_type == ClientMessageType.START_SESSION:
                    # Handle start_session
                    client_session_id = parsed.get("session_id")
                    if client_session_id:
                        logger.info(f"[{session.session_id}] Client session ID: {client_session_id}")

                    # Initialize STT client, LLM client, tool router, and turn detector
                    try:
                        stt_client = create_stt_client()
                        await stt_client.start_stream()

                        # Initialize LLM client
                        llm_client = create_llm_client()
                        logger.info(f"[{session.session_id}] LLM client initialized")

                        # Initialize tool router and register tools
                        tool_router = ToolRouter()
                        tool_router.register(PlayAudioTool(send_callback=_send_play_audio))
                        logger.info(f"[{session.session_id}] Tool router initialized with tools: {tool_router.available_tools}")

                        # Initialize TTS client
                        try:
                            tts_client = create_tts_client()
                            logger.info(f"[{session.session_id}] TTS client initialized")
                        except Exception as e:
                            logger.warning(f"[{session.session_id}] TTS not available: {e}")
                            tts_client = None

                        turn_detector = TurnDetector(on_turn_complete=on_turn_complete)

                        # Start transcript listener task
                        stop_event.clear()
                        transcript_task = asyncio.create_task(
                            transcript_listener(
                                websocket, stt_client, session, turn_detector, stop_event
                            )
                        )

                        session_started = True
                        logger.info(f"[{session.session_id}] Session started with STT, LLM, tools, and TTS")
                    except Exception as e:
                        logger.error(f"[{session.session_id}] Failed to start session: {e}")
                        await send_final_transcript(websocket, f"[Session Error: {e}]")

                elif msg_type == ClientMessageType.END_SESSION:
                    # Handle end_session
                    logger.info(f"[{session.session_id}] Session ending")
                    session_started = False

                    # Stop STT and wait for final transcripts
                    if stt_client:
                        stop_event.set()
                        await stt_client.close()

                        if transcript_task:
                            try:
                                await asyncio.wait_for(transcript_task, timeout=2.0)
                            except asyncio.TimeoutError:
                                logger.warning(f"[{session.session_id}] Transcript task timeout")
                                transcript_task.cancel()

                        stt_client = None
                        transcript_task = None

                    # Close LLM client
                    if llm_client:
                        await llm_client.close()
                        llm_client = None

                    # Close TTS client
                    if tts_client:
                        await tts_client.close()
                        tts_client = None

                    # Clear any remaining buffer
                    if turn_detector:
                        turn_detector.clear()
                        turn_detector = None

                    logger.info(f"[{session.session_id}] Session ended, turns: {session.turn_count}")

                else:
                    logger.warning(f"[{session.session_id}] Unknown message type: {msg_type}")

            elif "bytes" in message:
                # Handle audio chunk
                audio_data = message["bytes"]

                if session_started and stt_client:
                    await stt_client.send_audio(audio_data)
                else:
                    logger.warning(f"[{session.session_id}] Received audio before session start")

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"[{session.session_id}] WebSocket error: {e}")
    finally:
        # Cleanup
        if stt_client:
            stop_event.set()
            await stt_client.close()
        if llm_client:
            await llm_client.close()
        if tts_client:
            await tts_client.close()
        if transcript_task and not transcript_task.done():
            transcript_task.cancel()

    # Remove session on disconnect
    session_manager.remove_session(session.session_id)
    logger.info(f"WebSocket disconnected, session: {session.session_id}, active: {session_manager.active_sessions()}")
