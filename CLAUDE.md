# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Real-time streaming voice AI agent with ≤2 second end-to-end latency (audio input → audio output). The system accepts streaming audio, performs STT, routes through an LLM with tool-calling, executes a play_audio tool, and streams TTS output.

## Tech Stack

- **Backend:** FastAPI (Python), Uvicorn, asyncio
- **Frontend:** HTML/JS with WebSocket and Web Audio API
- **External APIs:** STT (Deepgram/AssemblyAI/Google), LLM with tool-calling, TTS (ElevenLabs/Google/Coqui)
- **Deployment:** Docker

## Commands

```bash
# Run development server
uvicorn app.main:app --reload

# Run with Docker
docker build -t voice-agent .
docker run -p 8000:8000 voice-agent
```

## Architecture

```
Client UI (Browser)
    │ WebSocket (/ws/talk)
    ▼
FastAPI Service
    │
    ▼
Session Manager (concurrent sessions)
    │
    ▼
Voice Pipeline
    ├── STT Client (streaming speech-to-text)
    ├── Turn Detection (end-of-speech via is_final/speech_final)
    ├── LLM Client (response generation + tool-calling)
    ├── Tool Router (executes play_audio)
    └── TTS Client (streaming text-to-speech)
    │
    ▼
Audio streamed back to client
```

## Project Structure

```
app/
├── main.py              # FastAPI entry point
├── config.py            # Configuration
├── logging.py           # Structured logging
├── schemas.py           # Data models
├── ws/websocket_handler.py
├── session/             # session_manager.py, session_state.py
├── metrics/metrics_collector.py
├── stt/stt_client.py
├── llm/llm_client.py
├── tts/tts_client.py
├── tools/               # tool_router.py, play_audio_tool.py
└── pipeline/voice_pipeline.py

client/
├── index.html
└── app.js
```

## API Endpoints

- `GET /health` → `{"status": "ok"}`
- `GET /metrics` → active_sessions, avg_latency_ms, cost breakdown (stt, llm, tts)
- `WebSocket /ws/talk` → bidirectional streaming (audio + JSON frames)

## WebSocket Protocol

**Client → Server:**
- `{"type": "start_session", "session_id": "..."}`
- Binary audio chunks
- `{"type": "end_session"}`

**Server → Client:**
- `{"type": "partial_transcript", "text": "..."}`
- `{"type": "final_transcript", "text": "..."}`
- `{"type": "play_audio", "track": "..."}` (tool execution)
- Binary TTS audio chunks

## Key Requirements

- **Latency target:** ≤2 seconds (speech_start → first TTS chunk)
- **Concurrency:** Multiple simultaneous sessions with clean teardown
- **Cost tracking:** Per-turn and per-conversation costs for STT, LLM, TTS
- **Latency tracking:** Per-stage metrics (stt_latency, llm_latency, tts_latency, total_latency)
- **Error handling:** Timeouts, disconnects, and cancellations

## Implementation Reference

See `.docs/voice-agent-implementation-plan.md` for the 15-step implementation guide with detailed success criteria for each step.
