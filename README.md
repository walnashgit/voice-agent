# Voice Agent

Real-time streaming voice AI agent with **≤ 2-second end-to-end latency** (audio input → audio output). The system accepts streaming audio from a browser, performs speech-to-text, routes through an LLM with tool-calling, and streams synthesized speech back to the client.

---

## Build & Run

### Prerequisites

- Python 3.12+
- API keys for Deepgram (STT + TTS) and Gemini (LLM)

Create a `.env` file in the project root:

```env
DEEPGRAM_API_KEY=your_key
GEMINI_API_KEY=your_key
TTS_PROVIDER=deepgram
```

### Local Development

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The app serves at `http://localhost:8000`.

### Docker

```bash
docker build -t voice-agent .
docker run -p 8000:8000 --env-file .env voice-agent
```

Or with Docker Compose:

```bash
docker-compose up
```

### API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Browser UI |
| `GET /health` | Health check → `{"status": "ok"}` |
| `GET /metrics` | Active sessions, latency breakdown, cost breakdown |
| `WebSocket /ws/talk` | Bidirectional streaming (audio + JSON) |

---

## Streaming & Concurrency Model

### WebSocket Protocol

The system uses a single WebSocket connection (`/ws/talk`) per client for bidirectional streaming:

**Client → Server:**
- `{"type": "start_session", "session_id": "..."}` — initiates a session
- Binary audio chunks — streamed microphone audio (webm/opus)
- `{"type": "end_session"}` — terminates session

**Server → Client:**
- `{"type": "partial_transcript", "text": "..."}` — interim STT results
- `{"type": "final_transcript", "text": "..."}` — completed utterance
- `{"type": "partial_assistant_message", "text": "..."}` — streaming LLM tokens
- Binary audio chunks — streamed TTS audio (MP3)
- `{"type": "play_audio", "track": "..."}` — tool execution event
- `{"type": "error", "stage": "...", "message": "..."}` — error notification

### Concurrency

- **Session isolation:** Each WebSocket connection gets its own `SessionState` with independent conversation history, turn counter, and cost accumulators. A singleton `SessionManager` tracks all active sessions.
- **Async pipeline:** The voice pipeline uses `asyncio` tasks. Within a single turn, the LLM producer task and TTS consumer task run concurrently via an `asyncio.Queue`, so LLM token generation is never blocked by TTS I/O.
- **Thread-safe metrics:** The global `MetricsCollector` uses a `threading.Lock` so concurrent sessions can safely update shared counters.
- **Clean teardown:** On WebSocket disconnect, the pipeline is stopped (with a 2-second timeout), the session is removed from the manager, and final costs are logged.

### Pipeline Architecture

```
Browser Microphone
    │  binary audio (webm/opus)
    ▼
WebSocket Handler (/ws/talk)
    │
    ▼
Voice Pipeline (per session)
    ├── STT Client ──► streaming transcripts
    ├── Turn Detector ──► end-of-speech detection
    ├── LLM Client ──► streaming token generation ──┐
    ├── Tool Router ──► play_audio execution         │ asyncio.Queue
    └── TTS Client ◄──────────────────────────────────┘
    │  binary audio (MP3)
    ▼
Browser Playback (MediaSource / Web Audio API)
```

---

## Techniques for ≤ 2s End-to-End Latency

The latency target is measured from the moment the user stops speaking to the first TTS audio chunk arriving at the client. The following techniques work together to achieve this:

1. **Streaming STT with fast endpointing.** Deepgram Nova-3 runs with `endpointing=300ms` and `utterance_end_ms=1000ms`, with VAD events enabled. This detects end-of-speech quickly rather than waiting for a long silence.

2. **Streaming LLM generation.** Gemini streams tokens via `generate_content_stream()`. The pipeline forwards each token chunk to TTS without waiting for the full response. Max output tokens are capped at 256 to keep responses concise for voice.

3. **Producer-consumer decoupling.** The LLM producer and TTS consumer run as concurrent asyncio tasks connected by a queue. TTS synthesis begins as soon as the first flushable text segment arrives — the pipeline doesn't wait for the full LLM response.

4. **Intelligent TTS buffering.** Text is flushed to TTS at sentence boundaries (punctuation) or after a 30-character minimum at word boundaries. This avoids both tiny fragments (which add HTTP overhead) and long waits (which delay first audio).

5. **Streaming TTS output.** Deepgram Aura-2 streams audio in 1024-byte chunks over HTTP. Each chunk is forwarded to the client immediately, so playback begins before synthesis completes.

6. **Non-blocking logging.** Stage metrics and turn traces are emitted via `run_in_executor()` to avoid blocking the hot path.

7. **Per-turn tracing.** High-resolution monotonic timestamps capture every stage boundary (speech onset, STT TTFB, LLM TTFT, TTS TTFA, playback start), enabling precise identification of latency bottlenecks.

---

## Latency Metrics

Every conversation turn is instrumented with a `TurnTrace` that records high-resolution monotonic timestamps (`time.monotonic()`) at each stage boundary. From these timestamps, the following latency metrics are computed in milliseconds. Per-turn values are logged after each turn; running averages across all turns are exposed via `GET /metrics`.

### Timestamps

The pipeline collects 12 timestamps per turn. Each is recorded exactly once (first-occurrence semantics for most) and all use `time.monotonic()` for clock-skew immunity.

```
 ① user_speech_start    ② user_speech_end
  │                        │
  ▼                        ▼
  ┌──── User Speaking ─────┐
                            │
 ③ stt_stream_start        │  ④ stt_first_token           ⑤ stt_final
  │                         │   │                            │
  ▼                         ▼   ▼                            ▼
  ┌──── STT Processing ─────────────────────────────────────┐
                                                             │
                                              ⑥ llm_request  │  ⑦ llm_first_token       ⑧ llm_last_token
                                               │              │   │                        │
                                               ▼              ▼   ▼                        ▼
                                               ┌──── LLM Generation ──────────────────────┐
                                                                                           │
                                                                        ⑨ tts_request      │  ⑩ tts_first_audio    ⑪ tts_last_audio
                                                                         │                 │   │                     │
                                                                         ▼                 ▼   ▼                     ▼
                                                                         ┌──── TTS Synthesis ───────────────────────┐
                                                                                               │
                                                                                          ⑫ bot_audio_play
```

| # | Timestamp | What It Represents | When / Where It Is Captured |
|---|---|---|---|
| ① | `user_speech_start_ts` | The moment the user begins speaking. | Deepgram fires a `SpeechStarted` VAD event. The event is enqueued as a `TranscriptResult(speech_started=True)` with `received_ts` set to `time.monotonic()` at creation time inside the SDK callback (`deepgram_client.py:_on_message`). The pipeline marks the trace on the first such event per turn (`voice_pipeline.py:242`). |
| ② | `user_speech_end_ts` | The moment the user stops speaking. | Deepgram returns a transcript result with `speech_final=True`, indicating end-of-utterance. The `received_ts` from that `TranscriptResult` is used (`voice_pipeline.py:267`). |
| ③ | `stt_stream_start_ts` | When the STT stream began processing audio for this turn. | Set to the same value as `user_speech_start_ts` — the first `SpeechStarted` event's timestamp. Both are marked together on the first speech event of a new turn (`voice_pipeline.py:250-251`). |
| ④ | `stt_first_token_ts` | When the first transcript text (interim or final) arrived from Deepgram. | Marked on the first `TranscriptResult` with non-empty `text`, using its `received_ts`. First-occurrence only (`voice_pipeline.py:255`). |
| ⑤ | `stt_final_ts` | When the final, committed transcript arrived. | Marked on the `speech_final=True` result, using its `received_ts` (`voice_pipeline.py:268`). This triggers the end of the STT stage. |
| ⑥ | `llm_request_ts` | When the LLM request was dispatched. | Marked immediately before calling `generate_response_stream()` (`voice_pipeline.py:342`). |
| ⑦ | `llm_first_token_ts` | When the first text token was received from the LLM stream. | Marked inside `llm_producer` on the first chunk with `chunk.text`. First-occurrence only (`voice_pipeline.py:366`). |
| ⑧ | `llm_last_token_ts` | When the last token was received from the LLM stream. | Marked after the `async for chunk` loop exits in `llm_producer` (`voice_pipeline.py:395`). |
| ⑨ | `tts_request_ts` | When the first text segment was sent to the TTS API. | Marked in `tts_consumer` just before calling `self._tts_client.stream()`. First-occurrence only (`voice_pipeline.py:435`). |
| ⑩ | `tts_first_audio_ts` | When the first audio byte was received from the TTS API. | Marked when the first 1024-byte audio chunk is yielded by `self._tts_client.stream()` (`voice_pipeline.py:439`). |
| ⑪ | `tts_last_audio_ts` | When the last audio chunk was received from TTS. | Marked after all TTS segments have been streamed and the consumer loop ends (`voice_pipeline.py:448`). |
| ⑫ | `bot_audio_play_ts` | When the first audio chunk was sent to the client over WebSocket. | Marked at the same point as `tts_first_audio_ts` — immediately before `send_bytes`. First-occurrence only (`voice_pipeline.py:440`). |

> **Note on timing accuracy:** Timestamps ①–⑤ use `received_ts` from `TranscriptResult`, which is set to `time.monotonic()` at object creation inside the Deepgram SDK callback thread. This means they reflect when Deepgram actually delivered the event, not when the asyncio event loop dequeued it.

### Computed Latency Metrics

All metrics are derived as `(end_timestamp − start_timestamp) × 1000` to produce milliseconds. Returns `None` if either timestamp is missing.

### Speech Detection Metrics
Note: Speech detection metrics are not accurate as speech detection requires more nuance handling and elimination noice from speech. In this implementation, Deepgram VAD detects noise as speech too. 

| Metric | Definition | How Collected |
|---|---|---|
| `speech_capture_delay` | Time from when the user starts speaking to when the STT stream begins processing. | `stt_stream_start_ts − user_speech_start_ts`. Speech start is marked on the first Deepgram VAD speech-started event; STT stream start is marked when the Deepgram connection begins receiving audio. |
| `endpointing_latency` | Time from when the user stops speaking to when STT produces the final transcript. | `stt_final_ts − user_speech_end_ts`. Speech end is marked on the Deepgram VAD speech-finished event; STT final is marked when Deepgram emits `is_final` with `speech_final=true` or an `utterance_end` event. |

### STT Metrics
Note: Accuracy of STT metrics depends on Speech detection metrics. Hence this is also not accurate in this implementation.

| Metric | Definition | How Collected |
|---|---|---|
| `stt_ttfb` | STT time-to-first-byte — time from STT stream start to the first interim transcript token. | `stt_first_token_ts − stt_stream_start_ts`. Marked when the first Deepgram transcript result (interim or final) arrives. |
| `stt_final_latency` | Time from user speech end to the final transcript. Equivalent to `endpointing_latency`. | `stt_final_ts − user_speech_end_ts`. Measures how quickly Deepgram finalizes the utterance after the user stops speaking. |

### Pipeline Orchestration

| Metric | Definition | How Collected |
|---|---|---|
| `orchestrator_delay` | Overhead between STT completion and LLM request dispatch. | `llm_request_ts − stt_final_ts`. Captures any buffering, turn detection, or processing between the final transcript arriving and the LLM call being made. |

### LLM Metrics

| Metric | Definition | How Collected |
|---|---|---|
| `llm_ttft` | LLM time-to-first-token — time from sending the request to receiving the first streamed token. | `llm_first_token_ts − llm_request_ts`. The request timestamp is marked just before calling `generate_content_stream()`; the first token timestamp is marked on the first yielded chunk. |
| `llm_generation_time` | Time spent generating tokens (first token to last token). | `llm_last_token_ts − llm_first_token_ts`. Measures the streaming generation duration excluding the initial wait. |
| `llm_total_latency` | Total LLM wall time from request to last token. | `llm_last_token_ts − llm_request_ts`. Equal to `llm_ttft + llm_generation_time`. |

### TTS Metrics

| Metric | Definition | How Collected |
|---|---|---|
| `tts_ttfa` | TTS time-to-first-audio — time from the first TTS HTTP request to the first audio chunk received. | `tts_first_audio_ts − tts_request_ts`. The request timestamp is marked when the first text segment is sent to Deepgram Aura-2; the first audio timestamp is marked on the first 1024-byte chunk yielded. |
| `tts_synthesis_time` | Duration of audio chunk streaming (first chunk to last chunk). | `tts_last_audio_ts − tts_first_audio_ts`. |
| `tts_total_latency` | Total TTS wall time from request to last audio chunk. | `tts_last_audio_ts − tts_request_ts`. Equal to `tts_ttfa + tts_synthesis_time`. |

### Playback & End-to-End

| Metric | Definition | How Collected |
|---|---|---|
| `audio_playback_delay` | Time from the first TTS audio chunk being produced to the first audio chunk being sent to the client WebSocket. | `bot_audio_play_ts − tts_first_audio_ts`. Captures any queuing delay between TTS output and WebSocket transmission. |
| `response_latency` | **Primary end-to-end metric.** Time from user speech end to the first audio chunk sent to the client. This is what the user perceives as "response time." | `bot_audio_play_ts − user_speech_end_ts`. This is the metric reported as `avg_latency_ms` in the `/metrics` endpoint. The ≤ 2s target applies to this value. |

### Aggregation

The global `MetricsCollector` accumulates all per-turn metric samples in lists. The `GET /metrics` endpoint returns the **running average** of each metric across all completed turns. Per-turn values are also logged as structured JSON via the `TurnTrace.to_log_dict()` method after each turn completes.

---

## STT, LLM, and TTS Provider Rationale

### STT: Deepgram Nova-3

- **Why:** Nova-3 offers best-in-class streaming accuracy with sub-300ms endpointing. The SDK supports real-time WebSocket connections with interim results, VAD events, and utterance-end detection — all critical for low-latency turn detection.
- **Alternatives considered:** AssemblyAI (planned but not yet integrated), Google Cloud STT. Deepgram was chosen for its speed and cost-effectiveness at $0.0077/min.

### LLM: Google Gemini (`gemini-3.1-flash-lite-preview`)

- **Why:** The `gemini-3.1-flash-lite-preview` model offers fast streaming with native tool-calling support at very low cost ($0.25/1M input tokens, $1.50/1M output tokens). As a "lite" variant, it prioritizes speed over reasoning depth — ideal for voice interactions where low time-to-first-token matters more than complex multi-step reasoning. Max output tokens are capped at 256 to keep spoken responses concise.
- **Local fallback:** Ollama with Llama 3.2 is supported for offline/development use (not tested), though it lacks streaming and tool-calling parity.

### TTS: Deepgram Aura-2

- **Why:** Deepgram Aura-2 (`aura2-asteria-en`) provides natural-sounding speech with low-latency HTTP streaming. Using the same vendor for both STT and TTS simplifies key management (a single `DEEPGRAM_API_KEY` covers both) and reduces operational overhead. The async streaming API yields MP3 audio in 1024-byte chunks at a 24 kHz sample rate, enabling first-byte playback within hundreds of milliseconds. Cost is competitive at ~$0.03/1K chars.
- **Alternatives available:** ElevenLabs Turbo v2.5 and Google Cloud TTS (Neural2) are also implemented and selectable via the `TTS_PROVIDER` environment variable. (These were not tested.)

---

## Cost Estimation, Logging, and Exposure

### Estimation Method

Costs are estimated using published per-unit pricing for each provider:

| Provider | Unit | Rate |
|---|---|---|
| Deepgram STT (Nova-3) | per minute of audio | $0.0077 |
| Gemini LLM (gemini-3.1-flash-lite-preview) | per 1M tokens | $0.25 input / $1.50 output |
| Deepgram TTS (Aura-2) | per character | $0.00003 |

- **STT cost** = connection elapsed time (minutes) × rate
- **LLM cost** = (input_tokens × input_rate) + (output_tokens × output_rate)
- **TTS cost** = character_count × per-character rate

### Logging

Costs are logged at two granularities:

- **Per-turn:** After each completed turn, the pipeline logs:
  ```
  [session_id] Turn cost: stt=$0.000129 llm=$0.000045 tts=$0.000082
  ```
- **Per-conversation:** When a session ends, cumulative costs are logged:
  ```
  [session_id] Session ended, turns: 3, conversation cost: stt=$0.000387 llm=$0.000135 tts=$0.000246 total=$0.000768
  ```

Each `SessionState` accumulates `total_stt_cost`, `total_llm_cost`, and `total_tts_cost` across turns.

### Exposure

The `GET /metrics` endpoint returns a JSON response with:

```json
{
  "active_sessions": 2,
  "total_turns": 15,
  "avg_latency_ms": 1450.0,
  "latency": {
    "stt_latency_ms": 320.0,
    "llm_latency_ms": 680.0,
    "tts_latency_ms": 450.0
  },
  "cost": {
    "total_stt_cost": 0.0154,
    "total_llm_cost": 0.0027,
    "total_tts_cost": 0.0049,
    "total_cost": 0.023
  }
}
```

The global `MetricsCollector` (thread-safe singleton) aggregates costs and latencies across all sessions.

---

## Failure Scenario: Mid-Turn WebSocket Disconnect

**Scenario:** The user is mid-utterance and their browser tab crashes or network drops.

**Expected System Behavior:**

1. **Detection:** FastAPI raises a `WebSocketDisconnect` exception on the next attempted send/receive.
2. **Pipeline stop:** The `finally` block in the WebSocket handler calls `pipeline.stop()` with a 2-second timeout. This cancels the transcript listener task and closes the STT connection gracefully (`send_close_stream()`).
3. **Task cleanup:** If the transcript listener task does not complete within the 2-second timeout, it is forcefully cancelled and a warning is logged.
4. **Session teardown:** The session is removed from the `SessionManager`. Final conversation costs (accumulated across all completed turns) are logged.
5. **Resource release:** The STT WebSocket connection is closed, HTTP clients for TTS are released, and no orphaned asyncio tasks remain.
6. **Metrics integrity:** The `MetricsCollector` decrements the active session count. Partial-turn costs (for the interrupted turn) are not added, so cost tracking remains accurate to completed turns only.

**No data is lost for other active sessions** — each session operates in isolation with its own pipeline, state, and asyncio tasks. The server continues serving other clients without interruption.

---

## Failure Scenario: LLM Error Response

**Scenario:** The Gemini API returns an error during streaming (e.g. rate limit exceeded, invalid API key, model overloaded, or network timeout).

**How to reproduce:** Set an invalid `GEMINI_API_KEY` in `.env` and send a voice message, or revoke/exhaust the API key's quota.

**Expected System Behavior:**

1. **Exception caught:** The `_on_turn_complete` method wraps the entire LLM → TTS pipeline in a `try-except`. When `generate_response_stream()` raises an exception (HTTP error, timeout, or SDK error), it is caught at `voice_pipeline.py:495`.
2. **Error logged:** The exception is logged with the session ID: `[session_id] LLM/TTS streaming error: <error details>`.
3. **User notified:** An `ErrorMessage` is sent to the client over the WebSocket: `{"type": "error", "stage": "llm", "message": "Failed to get a response. Please try again."}`. The browser UI displays this to the user.
4. **Trace discarded:** The current `TurnTrace` is set to `None`, so no partial/invalid latency metrics are recorded for this turn.
5. **No TTS triggered:** Since no LLM tokens were produced (or production was partial), no text is enqueued for TTS. No audio is sent to the client.
6. **Session remains active:** The STT stream, WebSocket connection, and session state are **not** torn down. The user can immediately speak again and the pipeline will process a new turn. Conversation history retains the user's utterance but no assistant response is added for the failed turn.
7. **Cost tracking:** No LLM or TTS costs are recorded for the failed turn. STT cost continues to accrue (the Deepgram connection remains open), which is accurate since audio was still being transcribed.
