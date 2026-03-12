import json
from typing import Any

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


async def handle_websocket(websocket: WebSocket) -> None:
    await websocket.accept()

    # Create session on connect
    session = session_manager.create_session()
    logger.info(f"WebSocket connected, session: {session.session_id}, active: {session_manager.active_sessions()}")

    session_started = False
    audio_buffer: list[bytes] = []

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
                    session_started = True
                    audio_buffer.clear()
                    logger.info(f"[{session.session_id}] Session started")

                elif msg_type == ClientMessageType.END_SESSION:
                    # Handle end_session
                    logger.info(f"[{session.session_id}] Session ended, received {len(audio_buffer)} audio chunks")
                    session_started = False

                    # Process accumulated audio (placeholder for STT pipeline)
                    if audio_buffer:
                        total_bytes = sum(len(chunk) for chunk in audio_buffer)
                        logger.info(f"[{session.session_id}] Total audio: {total_bytes} bytes")

                        # TODO: Send to STT pipeline (Step 7)
                        # For now, send a mock transcript
                        await send_final_transcript(websocket, "[Audio received - STT not yet implemented]")

                    audio_buffer.clear()

                else:
                    logger.warning(f"[{session.session_id}] Unknown message type: {msg_type}")

            elif "bytes" in message:
                # Handle audio chunk
                audio_data = message["bytes"]

                if session_started:
                    audio_buffer.append(audio_data)
                    logger.debug(f"[{session.session_id}] Audio chunk: {len(audio_data)} bytes (buffer: {len(audio_buffer)} chunks)")
                else:
                    logger.warning(f"[{session.session_id}] Received audio before session start")

    except WebSocketDisconnect:
        pass

    # Remove session on disconnect
    session_manager.remove_session(session.session_id)
    logger.info(f"WebSocket disconnected, session: {session.session_id}, active: {session_manager.active_sessions()}")
