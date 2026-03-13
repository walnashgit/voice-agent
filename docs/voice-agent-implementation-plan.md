# Streaming Voice Agent – Implementation Plan

## Objective

Build a **real-time streaming voice AI agent** that:

* Accepts **streaming audio input**
* Performs **streaming speech-to-text (STT)**
* Detects **end-of-turn speech**
* Sends transcripts to an **LLM with tool-calling**
* Executes a **Play Audio tool**
* Produces **streaming TTS audio output**
* Maintains **≤2 second latency** (speech start → first TTS chunk)
* Provides **metrics and cost tracking**
* Supports **multiple concurrent sessions**

---

# System Architecture

```
Client UI
   │
   │ WebSocket (/ws/talk)
   ▼
FastAPI Service
   │
   ▼
Session Manager
   │
   ▼
Voice Pipeline
   ├── STT Client
   ├── Turn Detection
   ├── LLM Client
   ├── Tool Router
   └── TTS Client
   │
   ▼
Audio streamed back to client
```

---

# Project Structure

```
voice_agent/
 ├── app/
 │   ├── main.py
 │   ├── config.py
 │   ├── logging.py
 │   ├── schemas.py
 │
 │   ├── ws/
 │   │   └── websocket_handler.py
 │
 │   ├── session/
 │   │   ├── session_manager.py
 │   │   └── session_state.py
 │
 │   ├── metrics/
 │   │   └── metrics_collector.py
 │
 │   ├── stt/
 │   │   └── stt_client.py
 │
 │   ├── llm/
 │   │   └── llm_client.py
 │
 │   ├── tts/
 │   │   └── tts_client.py
 │
 │   ├── tools/
 │   │   ├── tool_router.py
 │   │   └── play_audio_tool.py
 │
 │   └── pipeline/
 │       └── voice_pipeline.py
 │
 ├── client/
 │   ├── index.html
 │   └── app.js
 │
 ├── requirements.txt
 ├── Dockerfile
 └── README.md
```

---

# WebSocket Message Protocol

## Client → Server

### Start Session

```json
{
  "type": "start_session",
  "session_id": "abc123"
}
```

### Audio Chunk

Binary audio frames streamed continuously.

### End Session

```json
{
  "type": "end_session"
}
```

---

## Server → Client

### Partial Transcript

```json
{
  "type": "partial_transcript",
  "text": "play relaxing"
}
```

### Final Transcript

```json
{
  "type": "final_transcript",
  "text": "play relaxing piano music"
}
```

### Streaming TTS Audio

Binary audio chunks streamed to the client.

### Play Audio Tool

```json
{
  "type": "play_audio",
  "track": "relaxing_piano.mp3"
}
```

---

# Latency Definition

Latency is measured from:

```
speech_start → first TTS audio chunk emitted
```

NOT until TTS completes.

Example:

```
STT latency: 320ms
LLM latency: 450ms
TTS first chunk: 380ms

Total latency: 1.15s
```

---

# Metrics to Track

The system should track:

```
active_sessions
total_turns
avg_latency
stt_cost
llm_cost
tts_cost
```

Metrics must be exposed via:

```
GET /metrics
```

Example response:

```json
{
  "active_sessions": 2,
  "avg_latency_ms": 1250,
  "cost": {
    "stt": 0.12,
    "llm": 0.34,
    "tts": 0.09
  }
}
```

---

# Step-by-Step Implementation Plan

## Step 1 – Project Skeleton

### Goal

Create base FastAPI application.

### Tasks

Create files:

```
app/main.py
app/config.py
app/logging.py
app/schemas.py
requirements.txt
```

Add endpoint:

```
GET /health
```

Returns:

```json
{"status":"ok"}
```

### Success Criteria

Run:

```
uvicorn app.main:app --reload
```

Visit:

```
http://localhost:8000/health
```

Response:

```
{"status":"ok"}
```

---

# Step 2 – WebSocket Endpoint

### Goal

Implement:

```
/ws/talk
```

### Tasks

* Accept websocket connections
* Echo messages

Example logic:

```python
while True:
    message = await websocket.receive_text()
    await websocket.send_text(message)
```

### Success Criteria

Client connects and messages echo.

---

# Step 3 – Session Manager

### Goal

Manage concurrent sessions.

### SessionState

```
session_id
start_time
turn_count
conversation_history
```

### SessionManager

Functions:

```
create_session()
get_session()
remove_session()
active_sessions()
```

### Success Criteria

Session created on connect and removed on disconnect.

---

# Step 4 – Metrics Collector

### Goal

Track system metrics.

### Track

```
active_sessions
total_turns
latency_stats
cost_stats
```

Expose via:

```
GET /metrics
```

### Success Criteria

Metrics update when sessions start and end.

---

# Step 5 – Client UI

### Goal

Create minimal demo UI.

### Features

```
Start recording
Transcript display
Audio playback
```

### Technologies

```
HTML
JavaScript
WebSocket
Web Audio API
```

### Success Criteria

Browser sends microphone audio to backend.

---

# Step 6 – Audio Streaming Protocol

### Goal

Implement message format described earlier.

Server must correctly parse:

```
start_session
audio_chunk
end_session
```

### Success Criteria

Server handles different message types correctly.

---

# Step 7 – Streaming STT Client

### Goal

Integrate streaming speech-to-text.

Possible providers:

```
Deepgram
AssemblyAI
Google STT
```

### Interface

```python
class STTClient:

    async def start_stream()

    async def send_audio(chunk)

    async def receive_transcript()
```

Return:

```
partial transcript
final transcript
```

### Success Criteria

Audio input generates transcripts.

---

# Step 8 – Turn Detection

### Goal

Detect end of speech.

Use STT metadata:

```
is_final
speech_final
```

Logic:

```
partial transcripts → buffer
final transcript → send to LLM
```

### Success Criteria

LLM triggered only after final transcript.

---

# Step 9 – LLM Client

### Goal

Generate response with tool-calling.

### Interface

```python
async def generate_response(text)
```

Return format:

```json
{
  "text": "Playing relaxing piano music",
  "tool": {
    "name": "play_audio",
    "args": {
      "track": "piano"
    }
  }
}
```

### Success Criteria

User speech generates LLM response.

---

# Step 10 – Tool Router

### Goal

Execute tools invoked by LLM.

### Tool Registry

```
play_audio
```

### Behavior

Send event to client:

```json
{
  "type": "play_audio",
  "track": "piano.mp3"
}
```

### Success Criteria

Tool invocation triggers playback event.

---

# Step 11 – Streaming TTS

### Goal

Convert text responses into audio.

Possible providers:

```
ElevenLabs
Google TTS
Coqui
```

### Interface

```python
async def stream_tts(text)
```

Return audio chunks.

### Success Criteria

Client receives playable audio.

---

# Step 12 – Voice Pipeline Orchestrator

### Goal

Coordinate all components.

Pipeline flow:

```
audio chunk
→ STT
→ transcript
→ turn detection
→ LLM
→ tool execution
→ TTS
→ audio response
```

Use asyncio tasks.

### Success Criteria

Full conversation works end-to-end.

---

# Step 13 – Latency Measurement

Track:

```
stt_latency
llm_latency
tts_latency
total_latency
```

Measure:

```
speech_start → first TTS chunk
```

### Success Criteria

Latency visible in logs and metrics.

---

# Step 14 – Cost Tracking

Track cost for:

```
STT
LLM tokens
TTS
```

Expose via `/metrics`.

### Success Criteria

Cost per turn and conversation visible.

---

# Step 15 – Dockerization

Create:

```
Dockerfile
docker-compose.yml
```

Container must run with:

```
docker build
docker run
```

### Success Criteria

App runs fully in container.

---

# Final Deliverable

Working system with:

```
FastAPI service
/ws/talk websocket
/health endpoint
/metrics endpoint
streaming STT
LLM with tool calling
streaming TTS
client UI
Docker deployment
```

---

If you want, I can also create a **second markdown file specifically optimized for Codex/Claude Code agents** that contains **step-by-step prompts you can paste one by one**, which makes coding agents behave *much more reliably*.
