const WS_URL = `ws://${window.location.host}/ws/talk`;

let websocket = null;
let mediaRecorder = null;
let audioContext = null;
let isRecording = false;

// DOM elements
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const partialTranscript = document.getElementById('partialTranscript');
const finalTranscript = document.getElementById('finalTranscript');
const audioPlayer = document.getElementById('audioPlayer');
const audioStatus = document.getElementById('audioStatus');

// Audio chunks for playback
let audioChunks = [];

function updateStatus(status, isConnected = false, isRec = false) {
    statusText.textContent = status;
    statusDot.classList.toggle('connected', isConnected);
    statusDot.classList.toggle('recording', isRec);
}

function connectWebSocket() {
    websocket = new WebSocket(WS_URL);

    websocket.onopen = () => {
        updateStatus('Connected', true);
        startBtn.disabled = false;
    };

    websocket.onclose = () => {
        updateStatus('Disconnected', false);
        startBtn.disabled = true;
        stopRecording();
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
            partialTranscript.textContent = message.text || '-';
            break;
        case 'final_transcript':
            finalTranscript.textContent = message.text || '-';
            partialTranscript.textContent = '-';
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

        audioContext = new AudioContext({ sampleRate: 16000 });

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

        // Reset state
        audioChunks = [];
        partialTranscript.textContent = '-';
        finalTranscript.textContent = '-';
        audioPlayer.style.display = 'none';
        audioStatus.textContent = 'Listening...';

        updateStatus('Recording', true, true);
        startBtn.disabled = true;
        stopBtn.disabled = false;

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

    isRecording = false;
    updateStatus('Connected', true, false);
    startBtn.disabled = false;
    stopBtn.disabled = true;
}

// Event listeners
startBtn.addEventListener('click', startRecording);
stopBtn.addEventListener('click', stopRecording);

// Connect on page load
connectWebSocket();
