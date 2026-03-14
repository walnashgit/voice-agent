const WS_URL = `ws://${window.location.host}/ws/talk`;

let websocket = null;
let mediaRecorder = null;
let audioStream = null;
let isMuted = false;
let isSessionActive = false;

// DOM elements
const connectBtn = document.getElementById('connectBtn');
const muteBtn = document.getElementById('muteBtn');
const clearBtn = document.getElementById('clearBtn');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const transcriptContent = document.getElementById('transcriptContent');
const audioPlayer = document.getElementById('audioPlayer');
const audioStatus = document.getElementById('audioStatus');

// Transcript state
let currentPartialSpan = null;
let currentAssistantSpan = null;  // For streaming assistant text

// Audio streaming state
let mediaSource = null;
let sourceBuffer = null;
let audioQueue = [];  // Queue for chunks waiting to be appended
let isSourceBufferUpdating = false;
let streamingStarted = false;
let audioUnlocked = false;  // Track if audio has been unlocked by user gesture
let pendingChunkConversions = 0;  // Track in-flight blob→ArrayBuffer conversions
let currentAudioFormat = 'mp3';  // Track current audio format (mp3, wav, etc.)

// Web Audio API fallback state (for Firefox and browsers without MSE MP3 support)
let audioContext = null;
let webAudioNextTime = 0;  // When the next chunk should start playing
let useWebAudioFallback = false;
let webAudioChunksPlayed = 0;

// Unlock audio on user interaction (required for autoplay)
function unlockAudio() {
    if (audioUnlocked) return;

    // Create a short silent buffer and play it to unlock audio context
    const audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const buffer = audioContext.createBuffer(1, 1, 22050);
    const source = audioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(audioContext.destination);
    source.start(0);

    // Ensure the audio element is not muted
    audioPlayer.muted = false;

    audioUnlocked = true;
    console.log('Audio unlocked');
}

function updateStatus(status, isConnected = false, isRec = false, isConnecting = false) {
    statusText.textContent = status;
    statusDot.classList.toggle('connected', isConnected && !isRec && !isConnecting);
    statusDot.classList.toggle('connecting', isConnecting);
    statusDot.classList.toggle('recording', isRec);
}

let isConnecting = false;

function updateConnectButton() {
    connectBtn.classList.remove('active', 'connecting');
    if (isConnecting) {
        connectBtn.textContent = 'Starting...';
        connectBtn.classList.add('connecting');
        connectBtn.disabled = true;
    } else if (isSessionActive) {
        connectBtn.textContent = 'Stop';
        connectBtn.classList.add('active');
        connectBtn.disabled = false;
    } else {
        connectBtn.textContent = 'Start';
        connectBtn.disabled = !websocket || websocket.readyState !== WebSocket.OPEN;
    }
}

function updateMuteButton() {
    if (isMuted) {
        muteBtn.textContent = '🔇';
        muteBtn.classList.add('muted');
        muteBtn.title = 'Unmute microphone';
    } else {
        muteBtn.textContent = '🎙️';
        muteBtn.classList.remove('muted');
        muteBtn.title = 'Mute microphone';
    }
}

function appendFinalTranscript(text) {
    // Remove current partial if exists
    if (currentPartialSpan) {
        currentPartialSpan.remove();
        currentPartialSpan = null;
    }

    // Add final transcript
    const span = document.createElement('span');
    span.className = 'final';
    span.textContent = text + ' ';
    transcriptContent.appendChild(span);

    // Auto-scroll to bottom
    transcriptContent.scrollTop = transcriptContent.scrollHeight;
}

function appendErrorMessage(stage, message) {
    const br = document.createElement('br');
    transcriptContent.appendChild(br);

    const span = document.createElement('span');
    span.className = 'error-message';
    span.textContent = `⚠️ [${stage.toUpperCase()}] ${message}`;
    transcriptContent.appendChild(span);

    const br2 = document.createElement('br');
    transcriptContent.appendChild(br2);

    transcriptContent.scrollTop = transcriptContent.scrollHeight;
}

function updatePartialAssistantMessage(text) {
    // Create the assistant span on first chunk
    if (!currentAssistantSpan) {
        const br = document.createElement('br');
        transcriptContent.appendChild(br);

        currentAssistantSpan = document.createElement('span');
        currentAssistantSpan.className = 'assistant';
        transcriptContent.appendChild(currentAssistantSpan);
    }

    // Replace with full accumulated text so far
    currentAssistantSpan.textContent = '🤖 ' + text;

    // Auto-scroll to bottom
    transcriptContent.scrollTop = transcriptContent.scrollHeight;
}

function appendAssistantMessage(text) {
    if (currentAssistantSpan) {
        // Finalize the streaming span
        currentAssistantSpan.textContent = '🤖 ' + text;
        currentAssistantSpan = null;
    } else {
        // Fallback: no partial messages were sent (e.g. non-streaming LLM)
        const br = document.createElement('br');
        transcriptContent.appendChild(br);

        const span = document.createElement('span');
        span.className = 'assistant';
        span.textContent = '🤖 ' + text;
        transcriptContent.appendChild(span);
    }

    const br = document.createElement('br');
    transcriptContent.appendChild(br);

    // Auto-scroll to bottom
    transcriptContent.scrollTop = transcriptContent.scrollHeight;
}

function updatePartialTranscript(text) {
    // Create or update partial span
    if (!currentPartialSpan) {
        currentPartialSpan = document.createElement('span');
        currentPartialSpan.className = 'partial';
        transcriptContent.appendChild(currentPartialSpan);
    }
    currentPartialSpan.textContent = text;

    // Auto-scroll to bottom
    transcriptContent.scrollTop = transcriptContent.scrollHeight;
}

function clearTranscripts() {
    transcriptContent.innerHTML = '';
    currentPartialSpan = null;
}

function connectWebSocket() {
    websocket = new WebSocket(WS_URL);

    websocket.onopen = () => {
        updateStatus('Connected', true);
        connectBtn.disabled = false;
    };

    websocket.onclose = () => {
        updateStatus('Disconnected', false);
        connectBtn.disabled = true;
        muteBtn.disabled = true;
        if (isSessionActive) {
            cleanupSession();
        }
        // Try to reconnect after 2 seconds
        setTimeout(connectWebSocket, 2000);
    };

    websocket.onerror = (error) => {
        console.error('WebSocket error:', error);
        updateStatus('Connection error', false);
    };

    websocket.onmessage = (event) => {
        if (event.data instanceof Blob) {
            // Binary audio data
            handleAudioChunk(event.data);
        } else {
            // JSON message
            try {
                const message = JSON.parse(event.data);
                handleMessage(message);
            } catch (e) {
                console.log('Received text:', event.data);
            }
        }
    };
}

function handleMessage(message) {
    switch (message.type) {
        case 'session_ready':
            isConnecting = false;
            isSessionActive = true;
            updateStatus('Listening', true, true);
            updateConnectButton();
            updateMuteButton();
            muteBtn.disabled = false;
            audioStatus.textContent = 'Listening...';
            // Start recording now that the server pipeline (including Deepgram) is ready
            if (mediaRecorder && mediaRecorder.state === 'inactive') {
                mediaRecorder.start(100);
            }
            break;
        case 'partial_transcript':
            updatePartialTranscript(message.text);
            break;
        case 'final_transcript':
            appendFinalTranscript(message.text);
            break;
        case 'partial_assistant_message':
            updatePartialAssistantMessage(message.text);
            break;
        case 'assistant_message':
            appendAssistantMessage(message.text);
            break;
        case 'play_audio':
            audioStatus.textContent = `Playing: ${message.track}`;
            appendAssistantMessage(`🎵 Playing: ${message.track}`);
            break;
        case 'audio_start':
            handleAudioStart(message);
            break;
        case 'audio_end':
            handleAudioEnd();
            break;
        case 'error':
            appendErrorMessage(message.stage, message.message);
            break;
        default:
            console.log('Unknown message type:', message);
    }
}

function handleAudioStart(message) {
    console.log('Audio stream starting:', message);

    // Reset state
    audioQueue = [];
    isSourceBufferUpdating = false;
    streamingStarted = false;
    pendingChunkConversions = 0;
    currentAudioFormat = message.format || 'mp3';

    // Stop any current playback (including looping play_audio) and ensure unmuted
    audioPlayer.pause();
    audioPlayer.currentTime = 0;
    audioPlayer.loop = false;
    audioPlayer.muted = false;

    // WAV format: use fallback (accumulate and play), MediaSource doesn't support WAV
    if (currentAudioFormat === 'wav') {
        console.log('WAV format detected, using fallback playback');
        mediaSource = null;
        sourceBuffer = null;
        useWebAudioFallback = false;
        audioStatus.textContent = 'Receiving audio...';
        return;
    }

    // Check if MediaSource is supported and can handle MP3
    const mseSupported = window.MediaSource && MediaSource.isTypeSupported('audio/mpeg');
    console.log('MediaSource MP3 support:', mseSupported);

    if (!mseSupported) {
        console.warn('MediaSource does not support audio/mpeg, using Web Audio API fallback');
        mediaSource = null;
        sourceBuffer = null;
        useWebAudioFallback = true;
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        webAudioNextTime = 0;
        webAudioChunksPlayed = 0;
        audioStatus.textContent = 'Streaming audio...';
        return;
    }

    useWebAudioFallback = false;

    // Create new MediaSource
    mediaSource = new MediaSource();
    audioPlayer.src = URL.createObjectURL(mediaSource);

    mediaSource.addEventListener('sourceopen', () => {
        console.log('MediaSource opened');
        try {
            // Use audio/mpeg for MP3 streaming
            sourceBuffer = mediaSource.addSourceBuffer('audio/mpeg');
            sourceBuffer.mode = 'sequence';

            sourceBuffer.addEventListener('updateend', () => {
                isSourceBufferUpdating = false;
                processAudioQueue();
            });

            sourceBuffer.addEventListener('error', (e) => {
                console.error('SourceBuffer error:', e);
            });

            // Process any queued chunks
            processAudioQueue();
        } catch (e) {
            console.error('Failed to create SourceBuffer:', e);
            mediaSource = null;
            sourceBuffer = null;
        }
    });

    mediaSource.addEventListener('sourceended', () => {
        console.log('MediaSource ended');
    });

    mediaSource.addEventListener('error', (e) => {
        console.error('MediaSource error:', e);
        mediaSource = null;
        sourceBuffer = null;
    });

    audioStatus.textContent = 'Streaming audio...';
}

async function handleAudioChunk(blob) {
    // Increment BEFORE await so endStream knows chunks are still in-flight
    pendingChunkConversions++;

    // Convert blob to ArrayBuffer
    const arrayBuffer = await blob.arrayBuffer();
    pendingChunkConversions--;

    console.log(`Audio chunk received: ${arrayBuffer.byteLength} bytes, pending: ${pendingChunkConversions}`);

    // Web Audio API fallback: decode and schedule immediately
    if (useWebAudioFallback && audioContext) {
        try {
            const audioBuffer = await audioContext.decodeAudioData(arrayBuffer.slice(0));
            const source = audioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(audioContext.destination);

            const now = audioContext.currentTime;
            const startAt = webAudioNextTime > now ? webAudioNextTime : now;
            source.start(startAt);
            webAudioNextTime = startAt + audioBuffer.duration;
            webAudioChunksPlayed++;

            audioStatus.textContent = 'Playing...';
            console.log(`Web Audio: scheduled chunk at ${startAt.toFixed(3)}, duration ${audioBuffer.duration.toFixed(3)}`);
        } catch (e) {
            console.warn('Web Audio decode failed for chunk, queuing for fallback:', e);
            audioQueue.push(new Uint8Array(arrayBuffer));
        }
        return;
    }

    audioQueue.push(new Uint8Array(arrayBuffer));
    audioStatus.textContent = `Streaming audio... (${audioQueue.length} chunks queued)`;

    // Try to process the queue (MSE path)
    processAudioQueue();
}

function processAudioQueue() {
    // Can't process if no sourceBuffer yet or if it's updating
    if (!sourceBuffer || !mediaSource || isSourceBufferUpdating || mediaSource.readyState !== 'open') {
        return;
    }

    // Process all queued chunks
    if (audioQueue.length > 0) {
        isSourceBufferUpdating = true;
        const chunk = audioQueue.shift();
        try {
            sourceBuffer.appendBuffer(chunk);

            // Start playback once we have some data
            if (!streamingStarted && audioPlayer.paused) {
                streamingStarted = true;
                audioPlayer.play().then(() => {
                    audioStatus.textContent = 'Playing...';
                }).catch(e => {
                    console.warn('Playback failed:', e);
                    audioStatus.textContent = 'Playback error';
                });
            }
        } catch (e) {
            console.error('Error appending buffer:', e);
            isSourceBufferUpdating = false;
        }
    }
}

async function handleAudioEnd() {
    console.log('Audio stream ended, chunks:', audioQueue.length);

    // Web Audio API fallback: chunks already playing, just update status when done
    if (useWebAudioFallback && audioContext) {
        const remainingTime = webAudioNextTime - audioContext.currentTime;
        console.log(`Web Audio: stream ended, ${webAudioChunksPlayed} chunks played, ${remainingTime.toFixed(2)}s remaining`);

        if (remainingTime > 0) {
            audioStatus.textContent = 'Playing...';
            setTimeout(() => {
                audioStatus.textContent = 'Playback complete';
            }, remainingTime * 1000 + 100);
        } else {
            audioStatus.textContent = 'Playback complete';
        }
        useWebAudioFallback = false;
        return;
    }

    // If MediaSource is not available, use fallback (accumulate and play)
    if (!mediaSource || !sourceBuffer) {
        console.log('Using fallback playback');

        if (audioQueue.length === 0) {
            audioStatus.textContent = 'No audio received';
            return;
        }

        // Combine all chunks into a single blob
        const mimeType = currentAudioFormat === 'wav' ? 'audio/wav' : 'audio/mpeg';
        const audioBlob = new Blob(audioQueue, { type: mimeType });
        audioQueue = [];

        const audioUrl = URL.createObjectURL(audioBlob);
        audioPlayer.src = audioUrl;
        audioPlayer.loop = (currentAudioFormat === 'wav');

        try {
            await audioPlayer.play();
            audioStatus.textContent = 'Playing...';

            // For WAV (play_audio tool), stop after 3 seconds
            if (currentAudioFormat === 'wav') {
                setTimeout(() => {
                    audioPlayer.pause();
                    audioPlayer.currentTime = 0;
                    audioPlayer.loop = false;
                    audioStatus.textContent = 'Playback complete';
                    URL.revokeObjectURL(audioUrl);
                }, 3000);
            }
        } catch (e) {
            console.error('Fallback playback failed:', e);
            audioStatus.textContent = 'Playback error';
        }

        audioPlayer.onended = () => {
            audioStatus.textContent = 'Playback complete';
            URL.revokeObjectURL(audioUrl);
        };
        return;
    }

    // Wait for any remaining chunks to be processed, then end the stream
    const endStream = () => {
        if (audioQueue.length > 0 || isSourceBufferUpdating || pendingChunkConversions > 0) {
            // Still processing or converting, wait a bit
            setTimeout(endStream, 50);
            return;
        }

        if (mediaSource && mediaSource.readyState === 'open') {
            try {
                mediaSource.endOfStream();
                audioStatus.textContent = 'Playing...';
            } catch (e) {
                console.error('Error ending stream:', e);
            }
        }
    };

    endStream();

    // Update status when playback ends
    audioPlayer.onended = () => {
        audioStatus.textContent = 'Playback complete';
    };
}

async function startSession() {
    // Unlock audio during user gesture (required for autoplay)
    unlockAudio();

    // Show connecting state immediately
    isConnecting = true;
    updateStatus('Connecting...', false, false, true);
    updateConnectButton();

    try {
        audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
            }
        });

        // Use MediaRecorder for simplicity
        mediaRecorder = new MediaRecorder(audioStream, {
            mimeType: 'audio/webm;codecs=opus'
        });

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0 && websocket?.readyState === WebSocket.OPEN && !isMuted) {
                websocket.send(event.data);
            }
        };

        isMuted = false;

        // Reset audio state
        audioQueue = [];
        streamingStarted = false;

        // Stop any current playback
        audioPlayer.pause();
        if (audioPlayer.src && audioPlayer.src.startsWith('blob:')) {
            URL.revokeObjectURL(audioPlayer.src);
        }
        audioPlayer.src = '';
        audioStatus.textContent = 'Initializing...';

        // Send start_session message — session becomes active when server responds with session_ready
        // MediaRecorder starts after session_ready to avoid sending audio before Deepgram is ready
        websocket.send(JSON.stringify({
            type: 'start_session',
            session_id: crypto.randomUUID()
        }));

    } catch (error) {
        console.error('Error starting session:', error);
        isConnecting = false;
        updateStatus('Connected', true);
        updateConnectButton();
        alert('Could not access microphone. Please allow microphone access.');
    }
}

function cleanupSession() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    if (audioStream) {
        audioStream.getTracks().forEach(track => track.stop());
        audioStream = null;
    }

    // Clear any remaining partial transcript
    if (currentPartialSpan) {
        currentPartialSpan.remove();
        currentPartialSpan = null;
    }

    isSessionActive = false;
    isConnecting = false;
    isMuted = false;
    muteBtn.disabled = true;
    updateConnectButton();
    updateMuteButton();
}

function stopSession() {
    if (websocket?.readyState === WebSocket.OPEN) {
        websocket.send(JSON.stringify({ type: 'end_session' }));
    }

    cleanupSession();
    updateStatus('Connected', true, false);
    audioStatus.textContent = 'Waiting for response...';
}

function toggleConnect() {
    if (isSessionActive) {
        stopSession();
    } else {
        startSession();
    }
}

function toggleMute() {
    isMuted = !isMuted;
    updateMuteButton();

    if (isMuted) {
        updateStatus('Muted', true, false);
    } else {
        updateStatus('Listening', true, true);
    }
}

// Event listeners
connectBtn.addEventListener('click', toggleConnect);
muteBtn.addEventListener('click', toggleMute);
clearBtn.addEventListener('click', clearTranscripts);

// Connect on page load
connectWebSocket();
