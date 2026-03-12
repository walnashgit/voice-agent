from fastapi import FastAPI, WebSocket

from app.config import get_settings
from app.logging import setup_logging
from app.schemas import HealthResponse
from app.ws.websocket_handler import handle_websocket

settings = get_settings()
logger = setup_logging(debug=settings.debug)

app = FastAPI(
    title=settings.app_name,
    description="Real-time streaming voice AI agent",
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@app.websocket("/ws/talk")
async def websocket_talk(websocket: WebSocket) -> None:
    await handle_websocket(websocket)
