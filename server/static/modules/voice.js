import { VoicePlayback } from './voice-playback.js';
import { VoiceVAD } from './voice-vad.js';
import { acquireVoiceStream } from './voice-mic.js';
import { basePath } from '/shared/base-path.js';

const MAX_RECORD_MS = 60_000;
// A duplex input (the meeting bridge) keeps its capture running between
// utterances: each one starts with the audio from just before the VAD heard it
// begin (starting the capture at speech start cut off the first syllables).
const DUPLEX_PRE_ROLL_MS = 800;
// Duplex: continuous speech goes to the server in parts this long, with no gap
// (the server keeps 60 s of audio at most, and a call is heard sooner).
const DUPLEX_SPLIT_MS = 30_000;
const PCM_BYTES_PER_MS = 32; // 16 kHz 16-bit mono
const ECHO_TAIL_MS = 1200;
// vad-web v5 uses 32 ms frames and is more accurate than the legacy model.
const VAD_MODEL = 'v5';
// Normal listening sensitivity when TTS is not playing.
const VAD_POSITIVE_THRESHOLD = 0.5;
const VAD_NEGATIVE_THRESHOLD = 0.35;
const VAD_MIN_SPEECH_MS = 400;
// During TTS, require sustained high-confidence speech before probing.
const BARGE_PROB_THRESHOLD = 0.75;
const BARGE_MIN_MS = 600;
const VAD_FRAME_MS = 32;
// Resume playback if the server never returns a probe verdict.
const BARGE_PROBE_TIMEOUT_MS = 2000;

function accumulateBargeMs(prevMs, probability, frameMs) {
  return probability >= BARGE_PROB_THRESHOLD ? prevMs + frameMs : prevMs;
}

export class VoiceManager {
  constructor() {
    this._ws = null;
    this._animaName = null;
    this._mode = 'ptt';
    this._recording = false;
    this._connected = false;
    this._startingRecording = false;
    this._pendingStop = false;
    this._audioContext = null;
    this._workletNode = null;
    this._mediaStream = null;
    this._mediaStreamPromise = null;
    this._aecAll = false;
    this._duplex = false;
    this._heldPcm = [];
    this._holdPcm = false;
    this._bargeCandidateMs = 0;
    this._bargeProbeActive = false;
    this._bargeProbeTimer = null;
    this._streamGeneration = 0;
    this._maxRecordTimer = null;
    // duplex: the capture is running while not recording, keeping the last moments
    this._standby = false;
    this._preRoll = [];
    this._preRollBytes = 0;
    this._playback = new VoicePlayback();
    this._playback.onPlaybackEnd = () => {
      this._lastPlaybackEndMs = performance.now();
      if (this._ttsPlaying) {
        this._ttsPlaying = false;
        this._emit('playbackEnd');
      }
    };
    this._playback.onCaption = (text) => this._emit('caption', { text });
    this._pendingCaption = null;
    this._vad = null;
    this._ttsPlaying = false;
    this._lastPlaybackEndMs = 0;
    // what the microphone hears (VAD): speech now, and when the last speech ended
    this._hearingSpeech = false;
    this._lastSpeechEndMs = 0;
    this._listeners = {};
    this._reconnectTimer = null;
    this._reconnectAttempts = 0;
    this._maxReconnectAttempts = 5;
    this._connGen = 0;
  }

  on(event, fn) {
    if (!this._listeners[event]) this._listeners[event] = [];
    this._listeners[event].push(fn);
  }

  off(event, fn) {
    if (!this._listeners[event]) return;
    this._listeners[event] = this._listeners[event].filter((f) => f !== fn);
  }

  _emit(event, data) {
    (this._listeners[event] || []).forEach((f) => f(data));
  }

  /**
   * @param {string} animaName
   * @param {Record<string, string> | null} [params] extra query parameters
   *   (e.g. `{mode: 'meeting', ...}` for the meeting bridge)
   */
  connect(animaName, params = null) {
    this.disconnect();
    this._animaName = animaName;
    this._connectParams = params;
    const gen = ++this._connGen;

    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const query = params ? `?${new URLSearchParams(params).toString()}` : '';
    const url = `${protocol}//${location.host}${basePath}/ws/voice/${encodeURIComponent(animaName)}${query}`;

    return new Promise((resolve, reject) => {
      let settled = false;
      this._ws = new WebSocket(url);
      this._ws.binaryType = 'arraybuffer';

      this._ws.onopen = () => {
        if (gen !== this._connGen) return;
        settled = true;
        this._connected = true;
        this._reconnectAttempts = 0;
        this._emit('connected');
        // connect() tore the VAD and microphone down; an automatic reconnect has no
        // caller to call setMode('vad') again, so listening would silently stop.
        if (this._mode === 'vad' && !this._vad) this._startVAD();
        resolve();
      };
      this._ws.onclose = (e) => {
        if (gen !== this._connGen) return;
        this._connected = false;
        if (!settled) {
          settled = true;
          reject(new Error('WebSocket closed before open'));
          return;
        }
        this._emit('disconnected', { code: e.code });
        this._tryReconnect();
      };
      this._ws.onerror = () => {
        if (gen !== this._connGen) return;
        this._emit('error', { message: 'WebSocket error' });
      };
      this._ws.onmessage = (e) => {
        if (gen !== this._connGen) return;
        this._handleMessage(e);
      };
    });
  }

  disconnect() {
    this._cancelBargeProbe();
    this._streamGeneration++;
    this._mediaStreamPromise = null;
    this._pendingStop = true;
    this._stopRecordingInternal();
    if (this._ws) {
      this._ws.close();
      this._ws = null;
    }
    this._connected = false;
    this._animaName = null;
    if (this._reconnectTimer) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    this._playback.destroy();
    this._playback = new VoicePlayback();
    this._playback.onPlaybackEnd = () => {
      this._lastPlaybackEndMs = performance.now();
      if (this._ttsPlaying) {
        this._ttsPlaying = false;
        this._emit('playbackEnd');
      }
    };
    this._playback.onCaption = (text) => this._emit('caption', { text });
    this._pendingCaption = null;
    this._hearingSpeech = false;
    if (this._vad) {
      this._vad.destroy();
      this._vad = null;
    }
    this._clearHeldPcm();
    this._releaseMediaStream();
  }

  async _ensureMediaStream() {
    if (this._mediaStream && this._mediaStream.active !== false) return this._mediaStream;
    const generation = this._streamGeneration;
    if (!this._mediaStreamPromise) {
      this._mediaStreamPromise = acquireVoiceStream();
    }
    const streamPromise = this._mediaStreamPromise;
    try {
      const { stream, aecAll, duplex } = await streamPromise;
      if (generation !== this._streamGeneration || !this._connected) {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error('Voice disconnected');
      }
      this._aecAll = aecAll;
      this._duplex = Boolean(duplex);
      this._mediaStream = stream;
      return stream;
    } finally {
      if (this._mediaStreamPromise === streamPromise) this._mediaStreamPromise = null;
    }
  }

  _releaseMediaStream() {
    if (this._standby) this._stopRecordingInternal();
    if (this._mediaStream) {
      this._mediaStream.getTracks().forEach((t) => t.stop());
      this._mediaStream = null;
    }
    this._aecAll = false;
    this._duplex = false;
  }

  _clearHeldPcm() {
    this._heldPcm = [];
    this._holdPcm = false;
  }

  _flushHeldPcm() {
    const chunks = this._heldPcm;
    this._heldPcm = [];
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      chunks.forEach((chunk) => this._ws.send(chunk));
    }
    this._holdPcm = false;
  }

  /**
   * @param {{standby?: boolean}} [options] standby: only open the capture (duplex),
   *   so that the next recording starts at once and with its first moments.
   */
  async startRecording({ standby = false } = {}) {
    if (this._recording || this._startingRecording || !this._connected) return;
    if (this._standby && this._audioContext) {
      if (!standby) this._recordFromStandby();
      return;
    }

    if (this._ttsPlaying && !this._holdPcm && !this._duplex) {
      this.interrupt();
    }

    this._startingRecording = true;
    this._pendingStop = false;

    try {
      const mediaStream = await this._ensureMediaStream();

      if (this._pendingStop || !this._connected) {
        if (this._mode !== 'vad') this._releaseMediaStream();
        this._startingRecording = false;
        this._pendingStop = false;
        return;
      }

      this._audioContext = new AudioContext({ sampleRate: 48000 });

      // Resolve against this module's URL so the /app/ base path and version
      // prefix are preserved (an absolute '/modules/...' 404s behind nginx).
      await this._audioContext.audioWorklet.addModule(
        new URL('./voice-worklet.js', import.meta.url),
      );

      if (this._pendingStop) {
        this._audioContext.close();
        this._audioContext = null;
        if (this._mode !== 'vad') this._releaseMediaStream();
        this._startingRecording = false;
        this._pendingStop = false;
        return;
      }

      const source = this._audioContext.createMediaStreamSource(mediaStream);
      this._workletNode = new AudioWorkletNode(this._audioContext, 'voice-pcm-processor', {
        processorOptions: { sampleRate: this._audioContext.sampleRate },
      });

      this._workletNode.port.onmessage = (e) => {
        if (this._standby && !this._recording) this._keepPreRoll(e.data);
        else if (this._holdPcm) this._heldPcm.push(e.data);
        else if (this._ws && this._ws.readyState === WebSocket.OPEN) this._ws.send(e.data);
      };

      const silentGain = this._audioContext.createGain();
      silentGain.gain.value = 0;
      source.connect(this._workletNode);
      this._workletNode.connect(silentGain);
      silentGain.connect(this._audioContext.destination);

      this._startingRecording = false;
      if (standby) {
        this._standby = true;
        return;
      }
      this._recording = true;
      this._armRecordTimer();
      this._emit('recordingStart');
    } catch (err) {
      this._startingRecording = false;
      this._pendingStop = false;
      this._clearHeldPcm();
      if (this._connected) {
        this._emit('error', { message: `Microphone error: ${err.message}` });
      }
    }
  }

  stopRecording() {
    if (this._startingRecording) {
      this._pendingStop = true;
      this._clearHeldPcm();
      this._emit('recordingStop');
      return;
    }
    if (!this._recording) {
      this._clearHeldPcm();
      return;
    }
    this._endRecording();
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify({ type: 'speech_end' }));
    }
    this._emit('recordingStop');
  }

  // Abort a VAD noise blip without interrupting the current reply.
  discardRecording() {
    if (this._startingRecording) {
      this._pendingStop = true;
      this._clearHeldPcm();
      this._emit('recordingStop');
      return;
    }
    if (!this._recording) {
      this._clearHeldPcm();
      return;
    }
    this._endRecording();
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify({ type: 'discard_audio' }));
    }
    this._emit('recordingStop');
  }

  // A recording ends: a duplex VAD input goes back to standby, anything else closes its capture.
  _endRecording() {
    if (this._duplex && this._mode === 'vad' && this._connected) {
      this._recording = false;
      this._clearRecordTimer();
      this._clearHeldPcm();
      this._standby = true;
      return;
    }
    this._stopRecordingInternal();
    if (this._mode !== 'vad') this._releaseMediaStream();
  }

  _recordFromStandby() {
    const chunks = this._preRoll;
    this._preRoll = [];
    this._preRollBytes = 0;
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      chunks.forEach((chunk) => this._ws.send(chunk));
    }
    this._recording = true;
    this._armRecordTimer();
    this._emit('recordingStart');
  }

  _keepPreRoll(chunk) {
    this._preRoll.push(chunk);
    this._preRollBytes += chunk.byteLength;
    const max = DUPLEX_PRE_ROLL_MS * PCM_BYTES_PER_MS;
    while (this._preRoll.length > 1 && this._preRollBytes - this._preRoll[0].byteLength >= max) {
      this._preRollBytes -= this._preRoll.shift().byteLength;
    }
  }

  _armRecordTimer() {
    this._clearRecordTimer();
    this._maxRecordTimer = this._duplex
      ? setTimeout(() => this._splitRecording(), DUPLEX_SPLIT_MS)
      : setTimeout(() => this.stopRecording(), MAX_RECORD_MS);
  }

  _clearRecordTimer() {
    if (this._maxRecordTimer) {
      clearTimeout(this._maxRecordTimer);
      this._maxRecordTimer = null;
    }
  }

  // Duplex: a long stretch of speech is sent in parts, the capture never pausing between them.
  _splitRecording() {
    this._maxRecordTimer = null;
    if (!this._recording) return;
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify({ type: 'speech_end' }));
    }
    this._armRecordTimer();
  }

  _stopRecordingInternal() {
    this._recording = false;
    this._standby = false;
    this._preRoll = [];
    this._preRollBytes = 0;
    this._clearRecordTimer();
    if (this._workletNode) {
      this._workletNode.disconnect();
      this._workletNode = null;
    }
    if (this._audioContext) {
      this._audioContext.close();
      this._audioContext = null;
    }
    this._clearHeldPcm();
  }

  _outputActive() {
    return this._playbackActive() || performance.now() - this._lastPlaybackEndMs < ECHO_TAIL_MS;
  }

  _playbackActive() {
    return this._ttsPlaying || this._playback.isPlaying || this._playback.queueLength > 0;
  }

  /** Send one JSON message to the server (dropped while not connected). */
  sendMessage(message) {
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify(message));
      return true;
    }
    return false;
  }

  interrupt() {
    this._cancelBargeProbe();
    this._pendingCaption = null;
    this._playback.stop();
    this._ttsPlaying = false;
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify({ type: 'interrupt' }));
    }
    this._emit('interrupted');
  }

  setMode(mode) {
    if (mode === this._mode) {
      // After disconnect, mode stays but VAD instance is gone — restart if needed.
      if (mode === 'vad' && !this._vad) this._startVAD();
      return;
    }
    this._mode = mode;
    if (mode === 'vad') {
      this._startVAD();
    } else {
      if (this._vad) this._vad.stop();
      if (!this._recording && !this._startingRecording) this._releaseMediaStream();
    }
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify({ type: 'config', vad_mode: mode }));
    }
    this._emit('modeChange', { mode });
  }

  async _startVAD() {
    if (this._vad) {
      const vad = this._vad;
      let started = false;
      try {
        started = await vad.start();
      } catch (err) {
        if (this._connected && this._mode === 'vad') {
          this._emit('error', { message: `VAD error: ${err.message}` });
        }
      }
      if (!started && this._vad === vad) {
        vad.destroy();
        this._vad = null;
        if (!this._recording && !this._startingRecording) this._releaseMediaStream();
      } else if (started && this._vad !== vad) {
        vad.destroy();
      } else if (started && (this._mode !== 'vad' || !this._connected)) {
        vad.stop();
        if (!this._recording && !this._startingRecording) this._releaseMediaStream();
      }
      return;
    }
    try {
      await this._ensureMediaStream();
    } catch (err) {
      if (this._connected && this._mode === 'vad') {
        this._emit('error', { message: `Microphone error: ${err.message}` });
      }
      return;
    }
    if (this._mode !== 'vad') {
      if (!this._recording && !this._startingRecording) this._releaseMediaStream();
      return;
    }
    if (this._duplex) {
      // the capture runs from now on, so even the first utterance keeps its start
      await this.startRecording({ standby: true });
      if (this._mode !== 'vad' || !this._connected || this._vad) {
        if (this._mode !== 'vad' && !this._recording && !this._startingRecording) this._releaseMediaStream();
        return;
      }
    }
    const vad = new VoiceVAD({
      model: VAD_MODEL,
      positiveSpeechThreshold: VAD_POSITIVE_THRESHOLD,
      negativeSpeechThreshold: VAD_NEGATIVE_THRESHOLD,
      minSpeechMs: VAD_MIN_SPEECH_MS,
      getStream: () => this._ensureMediaStream(),
      pauseStream: async () => {},
      resumeStream: () => this._ensureMediaStream(),
      onSpeechStart: () => {
        this._hearingSpeech = true;
        // A duplex input never hears our own output: keep listening while we speak.
        if (this._duplex) {
          this._holdPcm = false;
          this._heldPcm = [];
          this.startRecording();
          return;
        }
        if (this._outputActive() && (!this._aecAll || !this._playback.aecActive)) return;
        this._holdPcm = this._playbackActive();
        this._heldPcm = [];
        this._bargeCandidateMs = 0;
        this.startRecording();
      },
      onSpeechRealStart: () => {
        // Playback-time speech is confirmed by probability accumulation and
        // server-side STT; normal speech already streams without being held.
        if (this._playbackActive()) return;
        if (this._holdPcm) this._flushHeldPcm();
      },
      onFrameProcessed: (probabilities) => {
        if (!this._holdPcm || this._bargeProbeActive) return;
        this._bargeCandidateMs = accumulateBargeMs(
          this._bargeCandidateMs,
          probabilities.isSpeech,
          VAD_FRAME_MS,
        );
        if (this._bargeCandidateMs >= BARGE_MIN_MS) this._startBargeProbe();
      },
      onSpeechEnd: () => {
        this._heardSpeechEnd();
        this._finishVADRecording();
      },
      onMisfire: () => {
        this._heardSpeechEnd();
        this._finishVADRecording();
      },
    });
    this._vad = vad;
    let started = false;
    try {
      started = await vad.start();
    } catch (err) {
      if (this._connected && this._mode === 'vad') {
        this._emit('error', { message: `VAD error: ${err.message}` });
      }
    }
    if (!started || this._vad !== vad || this._mode !== 'vad' || !this._connected) {
      vad.destroy();
      if (this._vad === vad) {
        this._vad = null;
        if (!this._recording && !this._startingRecording) this._releaseMediaStream();
      }
    }
  }

  _heardSpeechEnd() {
    this._hearingSpeech = false;
    this._lastSpeechEndMs = performance.now();
  }

  _finishVADRecording() {
    if (this._bargeProbeActive || !this._holdPcm) this.stopRecording();
    else this.discardRecording();
    this._bargeCandidateMs = 0;
  }

  _startBargeProbe() {
    if (this._bargeProbeActive || !this._holdPcm) return;
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return;
    this._bargeProbeActive = true;
    this._playback.pause();
    this._ws.send(JSON.stringify({ type: 'barge_probe' }));
    this._flushHeldPcm();
    this._bargeProbeTimer = setTimeout(
      () => this._resolveBargeProbe(false),
      BARGE_PROBE_TIMEOUT_MS,
    );
  }

  _resolveBargeProbe(interrupt) {
    if (!this._bargeProbeActive) return;
    this._cancelBargeProbe();
    this._bargeCandidateMs = 0;
    this._clearHeldPcm();
    if (interrupt) {
      this._pendingCaption = null;
      this._playback.stop();
      this._ttsPlaying = false;
      this._emit('interrupted');
      return;
    }
    this._playback.resume();
    if (this._recording || this._startingRecording) this.discardRecording();
  }

  _cancelBargeProbe() {
    if (this._bargeProbeTimer) {
      clearTimeout(this._bargeProbeTimer);
      this._bargeProbeTimer = null;
    }
    this._bargeProbeActive = false;
    this._bargeCandidateMs = 0;
  }

  _handleMessage(event) {
    if (event.data instanceof ArrayBuffer) {
      // First chunk after a tts_start carries that sentence's subtitle.
      this._playback.enqueue(event.data, this._pendingCaption);
      this._pendingCaption = null;
      return;
    }
    try {
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case 'transcript':
          this._emit('transcript', { text: msg.text });
          break;
        case 'transcript_partial':
          this._emit('transcriptPartial', { text: msg.text });
          break;
        case 'barge_verdict':
          this._resolveBargeProbe(Boolean(msg.interrupt));
          break;
        case 'response_start':
          this._emit('responseStart');
          break;
        case 'response_text':
          this._emit('responseText', { text: msg.text, done: msg.done });
          break;
        case 'response_done':
          this._emit('responseDone', { emotion: msg.emotion });
          break;
        case 'emotion':
          this._emit('emotion', { emotion: msg.emotion });
          break;
        case 'tts_start':
          this._ttsPlaying = true;
          this._pendingCaption = msg.text || null;
          // ack: the meeting's 「はい」 said at once, before the reply is thought out
          this._emit('ttsStart', { ack: Boolean(msg.ack) });
          break;
        case 'tts_done':
          // a compressed (MP3) sentence is held until here, then decoded whole
          this._playback.flush();
          if (this._playback.queueLength === 0 && !this._playback.isPlaying) {
            this._ttsPlaying = false;
          }
          this._emit('ttsDone');
          break;
        case 'thinking_status':
          this._emit('thinkingStatus', msg.thinking);
          break;
        case 'thinking_delta':
          this._emit('thinkingDelta', { text: msg.text });
          break;
        case 'error':
          this._emit('error', { message: msg.message });
          break;
        case 'status':
          this._emit('status', { state: msg.state });
          break;
        case 'meeting_screen_request':
          // meeting mode: the server wants a picture of the meeting client (answer with sendMessage)
          this._emit('meetingScreenRequest', { id: msg.id });
          break;
        case 'meeting_chat':
          // meeting mode: write in the meeting chat (answer with sendMessage meeting_chat_result)
          this._emit('meetingChat', { id: msg.id, text: msg.text });
          break;
        case 'meeting_board':
          // meeting mode: show Markdown on the board shared in the meeting ("" takes it down;
          // answer with sendMessage meeting_board_result)
          this._emit('meetingBoard', { id: msg.id, text: msg.text });
          break;
        case 'meeting_leave':
          // meeting mode: the Anima leaves the meeting (answer with sendMessage meeting_leave_result,
          // then meeting_left once it has left)
          this._emit('meetingLeave', { id: msg.id });
          break;
      }
    } catch {
      // Ignore parse errors
    }
  }

  _tryReconnect() {
    if (this._reconnectAttempts >= this._maxReconnectAttempts || !this._animaName) return;
    const delay = Math.min(1000 * Math.pow(2, this._reconnectAttempts), 30000);
    this._reconnectAttempts++;
    // A try that fails before it opens (the server is still restarting) schedules the next one.
    this._reconnectTimer = setTimeout(() => {
      this.connect(this._animaName, this._connectParams).catch(() => this._tryReconnect());
    }, delay);
  }

  setVolume(v) {
    this._playback.setVolume(v);
  }

  get isConnected() {
    return this._connected;
  }
  get isRecording() {
    return this._recording;
  }
  get isTTSPlaying() {
    return this._ttsPlaying;
  }
  /** Milliseconds since the microphone last heard speech (VAD mode); 0 while it hears it. */
  get msSinceSpeech() {
    return this._hearingSpeech ? 0 : performance.now() - this._lastSpeechEndMs;
  }
  get mode() {
    return this._mode;
  }

  /** TTS再生時の正規化RMS(0..1)。`_playback` はdisconnectで再生成されるためgetterで都度参照。 */
  get ttsRMS() {
    return this._playback.rms;
  }
}

export const voiceManager = new VoiceManager();
