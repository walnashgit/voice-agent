import json
from typing import Any, Optional

from fastapi import WebSocket, WebSocketDisconnect

from app.logging import get_logger
from app.session.session_manager import session_manager
from app.schemas import ClientMessageType, ErrorMessage, SessionReadyMessage
from app.pipeline.voice_pipeline import VoicePipeline

logger = get_logger("websocket")


def parse_client_message(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"type": "unknown", "raw": text}


async def handle_websocket(websocket: WebSocket) -> None:
    await websocket.accept()

    session = session_manager.create_session()
    logger.info(f"WebSocket connected, session: {session.session_id}, active: {session_manager.active_sessions()}")

    pipeline: Optional[VoicePipeline] = None

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if "text" in message:
                parsed = parse_client_message(message["text"])
                msg_type = parsed.get("type")

                if msg_type == ClientMessageType.START_SESSION:
                    client_session_id = parsed.get("session_id")
                    if client_session_id:
                        logger.info(f"[{session.session_id}] Client session ID: {client_session_id}")

                    try:
                        pipeline = VoicePipeline(session=session, websocket=websocket)
                        await pipeline.start()
                        logger.info(f"[{session.session_id}] Session started via pipeline")
                        await websocket.send_text(SessionReadyMessage().model_dump_json())
                    except Exception as e:
                        logger.error(f"[{session.session_id}] Failed to start pipeline: {e}")
                        msg = ErrorMessage(stage="pipeline", message=str(e))
                        await websocket.send_text(msg.model_dump_json())

                elif msg_type == ClientMessageType.END_SESSION:
                    logger.info(f"[{session.session_id}] Session ending")
                    if pipeline:
                        await pipeline.stop()
                        pipeline = None
                    logger.info(
                        f"[{session.session_id}] Session ended, turns: {session.turn_count}, "
                        f"conversation cost: stt=${session.total_stt_cost:.6f} "
                        f"llm=${session.total_llm_cost:.6f} "
                        f"tts=${session.total_tts_cost:.6f} "
                        f"total=${session.total_cost:.6f}"
                    )

                else:
                    logger.warning(f"[{session.session_id}] Unknown message type: {msg_type}")

            elif "bytes" in message:
                if pipeline and pipeline.running:
                    await pipeline.send_audio(message["bytes"])
                else:
                    logger.warning(f"[{session.session_id}] Received audio before session start")

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"[{session.session_id}] WebSocket error: {e}")
    finally:
        if pipeline:
            await pipeline.stop()

    session_manager.remove_session(session.session_id)
    logger.info(
        f"WebSocket disconnected, session: {session.session_id}, "
        f"active: {session_manager.active_sessions()}, "
        f"conversation cost: stt=${session.total_stt_cost:.6f} "
        f"llm=${session.total_llm_cost:.6f} "
        f"tts=${session.total_tts_cost:.6f} "
        f"total=${session.total_cost:.6f}"
    )
