import asyncio
import os
import time
from typing import AsyncIterator, Optional

import certifi
from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType

from app.stt.base import BaseSTTClient, TranscriptResult
from app.config import get_settings
from app.logging import get_logger

# Fix SSL certificate verification on macOS
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

logger = get_logger("stt.deepgram")


class DeepgramSTTClient(BaseSTTClient):
    """Deepgram streaming STT client using SDK v6."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client: Optional[AsyncDeepgramClient] = None
        self.connection = None
        self._conn_context = None
        self._transcript_queue: asyncio.Queue[TranscriptResult] = asyncio.Queue()
        self._is_running = False
        self._listen_task: Optional[asyncio.Task] = None
        self._error: Optional[Exception] = None
        self._connection_start_time: Optional[float] = None  # Track connection duration for cost
        self._last_reported_cost: float = 0.0  # Track cost already reported to avoid double-counting
        self._ready_event: asyncio.Event = asyncio.Event()  # Gate for connection readiness

    async def start_stream(self) -> None:
        """Initialize the Deepgram live transcription connection."""
        self.client = AsyncDeepgramClient(api_key=self.api_key)

        # Connect with streaming options using v1 API for interim_results support
        # Note: Don't specify encoding - let Deepgram auto-detect webm/opus from browser
        self._conn_context = self.client.listen.v1.connect(
            model="nova-3",
            language="en",
            smart_format="true",
            interim_results="true",  # Get partial transcripts
            utterance_end_ms="1000",  # Detect end of speech
            vad_events="true",  # Voice activity detection
            endpointing="300",  # Faster endpointing
        )
        self.connection = await self._conn_context.__aenter__()

        # Set up event handlers
        self.connection.on(EventType.OPEN, self._on_open)
        self.connection.on(EventType.MESSAGE, self._on_message)
        self.connection.on(EventType.ERROR, self._on_error)
        self.connection.on(EventType.CLOSE, self._on_close)

        # Start listening in background
        self._is_running = True
        self._connection_start_time = time.monotonic()
        self._listen_task = asyncio.create_task(self._start_listening())

        # Wait for the connection to be fully open before returning
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("Deepgram connection OPEN event timed out after 5s, proceeding anyway")

        logger.info("Deepgram connection started")

    async def _start_listening(self) -> None:
        """Background task to start and maintain listening."""
        try:
            await self.connection.start_listening()
        except Exception as e:
            if self._is_running:
                logger.error(f"Listen task error: {e}")
                self._error = e
                self._is_running = False

    def _on_open(self, _) -> None:
        """Handle connection open event."""
        logger.info("Deepgram WebSocket opened")
        self._ready_event.set()

    def _on_message(self, message) -> None:
        """Handle incoming message events."""
        try:
            # Check message type
            msg_type = getattr(message, 'type', None)
            # logger.info(f"Received message type: {msg_type}")

            if msg_type == 'SpeechStarted':
                logger.debug("Deepgram VAD: speech started")
                try:
                    self._transcript_queue.put_nowait(TranscriptResult(
                        text="",
                        is_final=False,
                        speech_started=True,
                    ))
                except asyncio.QueueFull:
                    logger.warning("Transcript queue full, dropping speech_started event")
                return

            if msg_type == 'Results':
                # Process transcription result
                channel = message.channel
                if channel and channel.alternatives:
                    alt = channel.alternatives[0]
                    transcript = alt.transcript

                    if transcript:
                        is_final = getattr(message, 'is_final', False)
                        speech_final = getattr(message, 'speech_final', False)
                        confidence = getattr(alt, 'confidence', None)

                        logger.debug(f"Transcript: '{transcript}' (final={is_final}, speech_final={speech_final})")

                        # Put result in queue (sync operation from callback)
                        try:
                            self._transcript_queue.put_nowait(TranscriptResult(
                                text=transcript,
                                is_final=is_final,
                                confidence=confidence,
                                speech_final=speech_final,
                            ))
                        except asyncio.QueueFull:
                            logger.warning("Transcript queue full, dropping message")

        except Exception as e:
            logger.error(f"Error processing message: {e}")

    def _on_error(self, error) -> None:
        """Handle error events."""
        logger.error(f"Deepgram error: {error}")
        self._error = Exception(str(error))
        self._is_running = False

    def _on_close(self, _) -> None:
        """Handle connection close event."""
        logger.info("Deepgram connection closed")
        self._is_running = False

    @property
    def estimated_cost(self) -> float:
        """Return the incremental STT cost since the last call.

        Deepgram charges for the entire duration the WebSocket connection
        is open, regardless of whether audio is being sent.  We track
        wall-clock connection time and return only the *delta* since the
        last report so that per-turn add_cost() calls don't double-count.
        """
        if self._connection_start_time is None:
            return 0.0
        elapsed_seconds = time.monotonic() - self._connection_start_time
        elapsed_minutes = elapsed_seconds / 60.0
        total_cost = elapsed_minutes * get_settings().stt_cost_per_minute
        delta = total_cost - self._last_reported_cost
        self._last_reported_cost = total_cost
        return delta

    async def send_audio(self, audio_chunk: bytes) -> None:
        """Send an audio chunk to Deepgram."""
        if self.connection and self._is_running:
            logger.debug(f"Sending audio chunk: {len(audio_chunk)} bytes")
            await self.connection.send_media(audio_chunk)
        else:
            logger.warning(f"Cannot send audio: connection={self.connection is not None}, running={self._is_running}")

    async def receive_transcripts(self) -> AsyncIterator[TranscriptResult]:
        """Yield transcript results as they arrive."""
        while self._is_running or not self._transcript_queue.empty():
            try:
                result = await asyncio.wait_for(
                    self._transcript_queue.get(),
                    timeout=0.1
                )
                yield result
            except asyncio.TimeoutError:
                continue
        if self._error:
            raise self._error

    async def close(self) -> None:
        """Close the Deepgram connection."""
        self._is_running = False

        if self.connection:
            try:
                await self.connection.send_close_stream()
            except Exception as e:
                logger.warning(f"Error closing stream: {e}")

        if self._conn_context:
            try:
                await self._conn_context.__aexit__(None, None, None)
            except Exception as e:
                logger.warning(f"Error closing context: {e}")

        if self._listen_task and not self._listen_task.done():
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass

        logger.info("Deepgram connection finished")
