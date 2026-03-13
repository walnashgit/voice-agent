const WS_URL = `ws://${window.location.host}/ws/talk`;

let websocket = null;
let mediaRecorder = null;
let isRecording = false;

// DOM elements
const toggleBtn = document.getElementById('toggleBtn');
const clearBtn = document.getElementById('clearBtn');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const transcriptContent = document.getElementById('transcriptContent');
const audioPlayer = document.getElementById('audioPlayer');
const audioStatus = document.getElementById('audioStatus');

// Transcript state
let currentPartialSpan = null;

// Audio chunks for playback
let audioChunks = [];

function updateStatus(status, isConnected = false, isRec = false) {
    statusText.textContent = status;
    statusDot.classList.toggle('connected', isConnected && !isRec);
    statusDot.classList.toggle('recording', isRec);
}

function updateToggleButton() {
    if (isRecording) {
        toggleBtn.textContent = 'Stop Recording';
        toggleBtn.classList.add('recording');
    } else {
        toggleBtn.textContent = 'Start Recording';
        toggleBtn.classList.remove('recording');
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

function appendAssistantMessage(text) {
    // Add a line break before assistant response
    const br = document.createElement('br');
    transcriptContent.appendChild(br);

    // Add assistant message with different styling
    const span = document.createElement('span');
    span.className = 'assistant';
    span.textContent = '🤖 ' + text;
    transcriptContent.appendChild(span);

    // Add another line break after
    const br2 = document.createElement('br');
    transcriptContent.appendChild(br2);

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
        toggleBtn.disabled = false;
    };

    websocket.onclose = () => {
        updateStatus('Disconnected', false);
        toggleBtn.disabled = true;
        if (isRecording) {
            stopRecording();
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
        case 'partial_transcript':
            updatePartialTranscript(message.text);
            break;
        case 'final_transcript':
            appendFinalTranscript(message.text);
            break;
        case 'assistant_message':
            appendAssistantMessage(message.text);
            break;
        case 'play_audio':
            audioStatus.textContent = `Playing: ${message.track}`;
            break;
        default:
            console.log('Unknown message type:', message);
    }
}

function handleAudioChunk(blob) {
    audioChunks.push(blob);
    audioStatus.textContent = `Receiving audio... (${audioChunks.length} chunks)`;

    // Create playable audio from chunks
    const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
    const audioUrl = URL.createObjectURL(audioBlob);
    audioPlayer.src = audioUrl;
    audioPlayer.style.display = 'block';
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
            }
        });

        // Use MediaRecorder for simplicity
        mediaRecorder = new MediaRecorder(stream, {
            mimeType: 'audio/webm;codecs=opus'
        });

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0 && websocket?.readyState === WebSocket.OPEN) {
                websocket.send(event.data);
            }
        };

        // Send audio chunks every 100ms
        mediaRecorder.start(100);
        isRecording = true;

        // Reset audio state
        audioChunks = [];
        audioPlayer.style.display = 'none';
        audioStatus.textContent = 'Listening...';

        updateStatus('Recording', true, true);
        updateToggleButton();

        // Send start_session message
        websocket.send(JSON.stringify({
            type: 'start_session',
            session_id: crypto.randomUUID()
        }));

    } catch (error) {
        console.error('Error starting recording:', error);
        alert('Could not access microphone. Please allow microphone access.');
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
    }

    if (websocket?.readyState === WebSocket.OPEN) {
        websocket.send(JSON.stringify({ type: 'end_session' }));
    }

    // Clear any remaining partial transcript
    if (currentPartialSpan) {
        currentPartialSpan.remove();
        currentPartialSpan = null;
    }

    isRecording = false;
    updateStatus('Connected', true, false);
    updateToggleButton();
}

function toggleRecording() {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
}

// Event listeners
toggleBtn.addEventListener('click', toggleRecording);
clearBtn.addEventListener('click', clearTranscripts);

// Connect on page load
connectWebSocket();
