import asyncio
import json
from typing import Any, Optional

from fastapi import WebSocket, WebSocketDisconnect

from app.logging import get_logger
from app.session.session_manager import session_manager
from app.session.session_state import SessionState
from app.schemas import (
    ClientMessageType,
    PartialTranscriptMessage,
    FinalTranscriptMessage,
    PlayAudioMessage,
)
from app.stt.base import BaseSTTClient
from app.stt.stt_client import create_stt_client

logger = get_logger("websocket")


async def send_partial_transcript(websocket: WebSocket, text: str) -> None:
    message = PartialTranscriptMessage(text=text)
    await websocket.send_text(message.model_dump_json())


async def send_final_transcript(websocket: WebSocket, text: str) -> None:
    message = FinalTranscriptMessage(text=text)
    await websocket.send_text(message.model_dump_json())


async def send_play_audio(websocket: WebSocket, track: str) -> None:
    message = PlayAudioMessage(track=track)
    await websocket.send_text(message.model_dump_json())


async def send_audio_chunk(websocket: WebSocket, audio_data: bytes) -> None:
    await websocket.send_bytes(audio_data)


def parse_client_message(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"type": "unknown", "raw": text}


async def transcript_listener(
    websocket: WebSocket,
    stt_client: BaseSTTClient,
    session_id: str,
    stop_event: asyncio.Event,
) -> Optional[str]:
    """Background task to listen for transcripts and send them to the client."""
    final_transcript_parts: list[str] = []

    try:
        async for result in stt_client.receive_transcripts():
            if stop_event.is_set():
                break

            if result.is_final:
                final_transcript_parts.append(result.text)
                logger.info(f"[{session_id}] Final transcript: {result.text}")
                await send_final_transcript(websocket, result.text)
            else:
                logger.debug(f"[{session_id}] Partial transcript: {result.text}")
                await send_partial_transcript(websocket, result.text)

            # If speech_final is detected, we have a complete utterance
            if result.speech_final:
                logger.info(f"[{session_id}] Speech final detected")

    except Exception as e:
        logger.error(f"[{session_id}] Transcript listener error: {e}")

    return " ".join(final_transcript_parts) if final_transcript_parts else None


async def handle_websocket(websocket: WebSocket) -> None:
    await websocket.accept()

    # Create session on connect
    session = session_manager.create_session()
    logger.info(f"WebSocket connected, session: {session.session_id}, active: {session_manager.active_sessions()}")

    stt_client: Optional[BaseSTTClient] = None
    transcript_task: Optional[asyncio.Task] = None
    stop_event = asyncio.Event()
    session_started = False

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

                    # Initialize STT client
                    try:
                        stt_client = create_stt_client()
                        await stt_client.start_stream()

                        # Start transcript listener task
                        stop_event.clear()
                        transcript_task = asyncio.create_task(
                            transcript_listener(websocket, stt_client, session.session_id, stop_event)
                        )

                        session_started = True
                        logger.info(f"[{session.session_id}] Session started with STT")
                    except Exception as e:
                        logger.error(f"[{session.session_id}] Failed to start STT: {e}")
                        await send_final_transcript(websocket, f"[STT Error: {e}]")

                elif msg_type == ClientMessageType.END_SESSION:
                    # Handle end_session
                    logger.info(f"[{session.session_id}] Session ending")
                    session_started = False

                    # Stop STT and wait for final transcripts
                    if stt_client:
                        stop_event.set()
                        await stt_client.close()

                        if transcript_task:
                            # Give it a moment to process final transcripts
                            try:
                                await asyncio.wait_for(transcript_task, timeout=2.0)
                            except asyncio.TimeoutError:
                                logger.warning(f"[{session.session_id}] Transcript task timeout")
                                transcript_task.cancel()

                        stt_client = None
                        transcript_task = None

                    logger.info(f"[{session.session_id}] Session ended")

                else:
                    logger.warning(f"[{session.session_id}] Unknown message type: {msg_type}")

            elif "bytes" in message:
                # Handle audio chunk
                audio_data = message["bytes"]

                if session_started and stt_client:
                    await stt_client.send_audio(audio_data)
                    logger.debug(f"[{session.session_id}] Sent audio chunk: {len(audio_data)} bytes")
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
        if transcript_task and not transcript_task.done():
            transcript_task.cancel()

    # Remove session on disconnect
    session_manager.remove_session(session.session_id)
    logger.info(f"WebSocket disconnected, session: {session.session_id}, active: {session_manager.active_sessions()}")
