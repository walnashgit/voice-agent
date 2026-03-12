from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.logging import setup_logging
from app.schemas import HealthResponse, MetricsResponse
from app.metrics.metrics_collector import metrics_collector
from app.ws.websocket_handler import handle_websocket

settings = get_settings()
logger = setup_logging(debug=settings.debug)

app = FastAPI(
    title=settings.app_name,
    description="Real-time streaming voice AI agent",
)

# Serve static files from client directory
CLIENT_DIR = Path(__file__).parent.parent / "client"
app.mount("/static", StaticFiles(directory=CLIENT_DIR), name="static")


@app.get("/")
async def root():
    return FileResponse(CLIENT_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    return MetricsResponse(**metrics_collector.get_metrics())


@app.websocket("/ws/talk")
async def websocket_talk(websocket: WebSocket) -> None:
    await handle_websocket(websocket)
