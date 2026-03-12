from fastapi import WebSocket, WebSocketDisconnect

from app.logging import get_logger

logger = get_logger("websocket")


async def handle_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    logger.info("WebSocket connection accepted")

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if "text" in message:
                text = message["text"]
                logger.debug(f"Received text: {text}")
                await websocket.send_text(text)
            elif "bytes" in message:
                data = message["bytes"]
                logger.debug(f"Received binary: {len(data)} bytes")
                await websocket.send_bytes(data)

    except WebSocketDisconnect:
        pass

    logger.info("WebSocket disconnected")
