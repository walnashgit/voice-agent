import asyncio
import json
import time
import uuid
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
from app.metrics.metrics_collector import metrics_collector
from app.pipeline.turn_trace import TurnTrace
from app.schemas import (
    PartialTranscriptMessage,
    FinalTranscriptMessage,
    AssistantMessage,
    PlayAudioMessage,
    AudioStartMessage,
    AudioEndMessage,
    ErrorMessage,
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

        # Per-turn latency trace (reset each turn)
        self._trace: Optional[TurnTrace] = None
        # Timestamp of first audio chunk sent to STT in current turn
        self._audio_start_ts: Optional[float] = None

    @property
    def running(self) -> bool:
        return self._running

    # -- WebSocket send helpers --

    async def _send_json(self, message) -> None:
        await self._websocket.send_text(message.model_dump_json())

    async def _send_bytes(self, data: bytes) -> None:
        await self._websocket.send_bytes(data)

    # -- Trace helpers --

    def _new_trace(self) -> TurnTrace:
        """Create a fresh trace for a new turn."""
        turn_id = f"{self._session.session_id}:{self._session.turn_count + 1}:{uuid.uuid4().hex[:8]}"
        return TurnTrace(turn_id=turn_id)

    def _log_stage(self, trace: TurnTrace, stage: str, metrics: dict) -> None:
        """Log metrics for a completed pipeline stage without blocking the event loop.

        Timestamps are already captured before this is called, so the measured
        latency values are accurate. Only the JSON serialization + I/O is deferred.
        """
        # Capture values for the closure (avoid referencing mutable state later)
        sid = self._session.session_id
        turn_id = trace.turn_id
        snapshot = {k: v for k, v in metrics.items() if v is not None}
        if not snapshot:
            return

        def _do_log() -> None:
            logger.info(
                f"[{sid}] [{turn_id}] {stage} metrics: {json.dumps(snapshot)}"
            )

        asyncio.get_event_loop().run_in_executor(None, _do_log)

    def _emit_trace(self, trace: TurnTrace) -> None:
        """Log the full trace and record in metrics without blocking the pipeline.

        metrics_collector.turn_completed() is thread-safe (uses a Lock),
        so it's safe to call from the executor thread.
        """
        sid = self._session.session_id
        turn_id = trace.turn_id
        log_dict = trace.to_log_dict()

        def _do_emit() -> None:
            logger.info(
                f"[{sid}] [{turn_id}] Turn complete: {json.dumps(log_dict)}"
            )
            metrics_collector.turn_completed(trace)

        asyncio.get_event_loop().run_in_executor(None, _do_emit)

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
            # Mark when we first start sending audio to STT for this turn.
            # Audio streams continuously, but if no trace exists yet we note
            # the time so we can retroactively set user_speech_start when the
            # first transcript arrives.
            if self._audio_start_ts is None:
                self._audio_start_ts = time.monotonic()
            await self._stt_client.send_audio(audio_chunk)

    # -- Internal: transcript listener --

    async def _transcript_listener(self) -> None:
        """Background task: listens for STT transcripts and feeds the turn detector.

        Timestamps come from result.received_ts (captured in the STT callback
        thread when the event fires) so latency metrics reflect real event
        timing, not when the async loop dequeues them.
        """
        sid = self._session.session_id
        try:
            async for result in self._stt_client.receive_transcripts():
                if self._stop_event.is_set():
                    break

                # Lazily create a trace for the new turn on first speech
                if result.text.strip():
                    if self._trace is None:
                        self._trace = self._new_trace()
                        # user_speech_start ≈ when audio first arrived at STT
                        # (captured before any transcript was produced)
                        self._trace.mark_user_speech_start(self._audio_start_ts)
                        # stt_stream_start = same as audio start
                        self._trace.mark_stt_stream_start(self._audio_start_ts)

                    # First partial/final transcript token — use STT callback timestamp
                    self._trace.mark_stt_first_token(result.received_ts)

                if result.is_final:
                    self._turn_detector.add_final_transcript(result.text)
                    logger.info(f"[{sid}] Final transcript: {result.text}")
                    await self._send_json(FinalTranscriptMessage(text=result.text))
                else:
                    await self._send_json(PartialTranscriptMessage(text=result.text))

                if result.speech_final:
                    # VAD detected end of speech — use STT callback timestamp
                    if self._trace:
                        self._trace.mark_user_speech_end(result.received_ts)
                        self._trace.mark_stt_final(result.received_ts)
                        self._log_stage(self._trace, "STT", self._trace.stt_metrics())
                    logger.info(f"[{sid}] Turn complete (speech_final)")
                    self._session.increment_turn()
                    # Reset audio start for next turn
                    self._audio_start_ts = None
                    await self._turn_detector.end_turn()

        except Exception as e:
            logger.error(f"[{sid}] Transcript listener error: {e}")
            await self._send_json(ErrorMessage(
                stage="stt",
                message="Speech recognition failed. Please stop and restart the session.",
            ))

    # -- Internal: turn processing (LLM → Tools → TTS) --

    async def _on_turn_complete(self, utterance: str) -> None:
        """Called when a complete user turn is detected. Runs LLM → Tools → TTS."""
        sid = self._session.session_id
        trace = self._trace  # Capture current trace
        self._trace = None  # Allow next turn to start fresh

        self._session.add_message("user", utterance)

        if not self._llm_client:
            await self._send_json(ErrorMessage(
                stage="llm",
                message="AI service is not configured. Please check server settings.",
            ))
            return

        try:
            # LLM request
            if trace:
                trace.mark_llm_request()
            logger.info(f"[{sid}] Sending to LLM: {utterance}")

            response = await self._llm_client.generate_response(
                user_message=utterance,
                conversation_history=self._session.conversation_history[:-1],
            )

            # LLM response complete (non-streaming LLM: first_token ≈ last_token)
            if trace:
                trace.mark_llm_first_token()
                trace.mark_llm_last_token()
                self._log_stage(trace, "LLM", trace.llm_metrics())

            # Execute tool call if present
            if response.tool_call and self._tool_router:
                logger.info(f"[{sid}] Tool call: {response.tool_call.name}")
                result = await self._tool_router.execute(response.tool_call)
                logger.info(f"[{sid}] Tool result: {result.success} - {result.message}")

            # Send assistant text + TTS audio
            tts_cost = 0.0
            if response.text:
                self._session.add_message("assistant", response.text)
                await self._send_json(AssistantMessage(text=response.text))
                logger.info(f"[{sid}] Assistant: {response.text}")

                await self._stream_tts(response.text, trace)
                if self._tts_client:
                    tts_cost = self._tts_client.last_cost

            # Record costs for this turn
            stt_cost = self._stt_client.estimated_cost if self._stt_client else 0.0
            llm_cost = response.cost
            metrics_collector.add_cost(stt=stt_cost, llm=llm_cost, tts=tts_cost)
            logger.info(f"[{sid}] Turn cost: stt=${stt_cost:.6f} llm=${llm_cost:.6f} tts=${tts_cost:.6f}")

            # Emit trace
            if trace:
                self._emit_trace(trace)

        except Exception as e:
            logger.error(f"[{sid}] LLM error: {e}")
            self._trace = None
            await self._send_json(ErrorMessage(
                stage="llm",
                message="Failed to get a response. Please try again.",
            ))

    async def _stream_tts(self, text: str, trace: Optional[TurnTrace] = None) -> None:
        """Stream TTS audio to the client."""
        if not self._tts_client:
            return

        sid = self._session.session_id
        try:
            # Mark TTS request
            if trace:
                trace.mark_tts_request()

            logger.info(f"[{sid}] Starting TTS for: {text[:50]}...")
            await self._send_json(
                AudioStartMessage(
                    format=self._tts_client.audio_format,
                    sample_rate=self._tts_client.sample_rate,
                )
            )
            chunk_count = 0
            async for audio_chunk in self._tts_client.stream(text):
                if chunk_count == 0 and trace:
                    # First audio chunk received from TTS
                    trace.mark_tts_first_audio()
                    # Audio is sent to client immediately = playback begins
                    trace.mark_bot_audio_play()
                await self._send_bytes(audio_chunk)
                chunk_count += 1

            # Mark last audio chunk
            if trace and chunk_count > 0:
                trace.mark_tts_last_audio()
                self._log_stage(trace, "TTS", trace.tts_metrics())

            await self._send_json(AudioEndMessage())
            logger.info(f"[{sid}] TTS complete: {chunk_count} chunks sent")
        except Exception as e:
            logger.error(f"[{sid}] TTS error: {e}")
            await self._send_json(ErrorMessage(
                stage="tts",
                message="Audio synthesis failed. Response text is shown above.",
            ))
            await self._send_json(AudioEndMessage())

    async def _handle_play_audio(self, track: str) -> None:
        """Callback for the play_audio tool."""
        await self._send_json(PlayAudioMessage(track=track))
