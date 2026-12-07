/**
 * Audio playback queue for voice chat TTS output.
 * Decodes received audio chunks in arrival order and schedules each one on the
 * AudioContext clock to start exactly where the previous one ends: chaining on
 * `onended` left a gap at every chunk boundary (worse on a busy machine), which
 * made streamed speech sound choppy.
 *
 * Once RTC loopback AEC is up, output goes
 * gain → MediaStreamDestination → RTCPeerConnection pair → <audio srcObject>,
 * so Chrome-family AEC can use TTS as the echo reference.
 */
// Meeting bridge: play into a specific output (e.g. a virtual audio cable)
// and skip the AEC loopback (the meeting never plays our voice back to us).
let _outputOverride = null;

/**
 * @param {{sinkId?: string, disableAec?: boolean} | null} override
 */
export function setVoiceOutputOverride(override) {
  _outputOverride = override || null;
}

// Meeting bridge with a face made from the voice (meeting/face-stream.js): it runs on
// the playback's clock (attach(ctx) gets every new AudioContext, which is then made at
// once), sees each buffer before it is scheduled and may start it later so the face's
// frames for it are ready (place), and hears when playback stops (cancel).
let _tap = null;

/**
 * @param {{attach(ctx: AudioContext): void, place(buffer: AudioBuffer, startAt: number, ctx: AudioContext): number, cancel(): void} | null} tap
 */
export function setVoicePlaybackTap(tap) {
  _tap = tap || null;
}

// Meeting bridge: speech starts only when the gate says so (nobody else is talking). It is
// asked when playback would start from silence; while it says no, the chunks wait in the
// queue and it is asked again every GATE_RETRY_MS. A speech that has started is not held.
let _gate = null;
const GATE_RETRY_MS = 150;

/**
 * @param {(() => boolean) | null} gate true when speech may start now
 */
export function setVoicePlaybackGate(gate) {
  _gate = gate || null;
}

// Head room when playback (re)starts, so the first chunk is not scheduled in the past.
const START_LEAD_SEC = 0.05;

function isWav(data) {
  const head = new Uint8Array(data, 0, Math.min(4, data.byteLength));
  return head.length === 4 && head[0] === 0x52 && head[1] === 0x49 && head[2] === 0x46 && head[3] === 0x46; // RIFF
}

export class VoicePlayback {
  constructor() {
    this._ctx = null;
    this._queue = [];
    this._playing = false;
    this._paused = false;
    this._sources = new Set();
    this._nextStartTime = 0;
    this._decodeChain = Promise.resolve();
    this._decoding = 0;
    this._generation = 0;
    // pieces of a compressed (MP3) stream, held until the sentence ends: see flush()
    this._pendingParts = [];
    this._pendingCaption = null;
    this._captionTimers = new Set();
    this._gateTimer = 0;
    this._gainNode = null;
    this._volume = 1.0;
    this._onPlaybackStart = null;
    this._onPlaybackEnd = null;
    this._onCaption = null;
    this._aecActive = false;
    this._aecFailed = false;
    this._aecStarting = false;
    this._msDest = null;
    this._pc1 = null;
    this._pc2 = null;
    this._aecAudio = null;
    this._analyser = null;
    if (_tap) this._ensureContext();
  }

  _ensureContext() {
    if (this._ctx && this._ctx.state === 'closed') {
      this._teardownAec();
      this._ctx = null;
      this._gainNode = null;
    }
    if (!this._ctx) {
      this._ctx = new AudioContext();
      if (_outputOverride?.sinkId && typeof this._ctx.setSinkId === 'function') {
        this._ctx.setSinkId(_outputOverride.sinkId).catch((err) => {
          console.warn('[VoicePlayback] setSinkId failed:', err);
        });
      }
      this._gainNode = this._ctx.createGain();
      this._gainNode.gain.value = this._volume;
      // RMS tap for lip-sync: gain -> analyser (+ destination downstream).
      this._analyser = this._ctx.createAnalyser();
      this._analyser.fftSize = 512;
      this._analyser.smoothingTimeConstant = 0.5;
      this._gainNode.connect(this._analyser);
      this._gainNode.connect(this._ctx.destination);
      if (!_outputOverride?.disableAec) this._startAecLoopback();
      if (_tap) _tap.attach(this._ctx);
    }
    if (this._ctx.state === 'suspended' && !this._paused) {
      this._ctx.resume();
    }
  }

  get aecActive() {
    return this._aecActive;
  }

  async _startAecLoopback() {
    if (this._aecFailed || this._aecActive || this._aecStarting) return;
    this._aecStarting = true;
    const ctx = this._ctx;
    const res = { pc1: null, pc2: null, msDest: null, audio: null };
    try {
      res.msDest = ctx.createMediaStreamDestination();
      res.pc1 = new RTCPeerConnection();
      res.pc2 = new RTCPeerConnection();
      res.pc1.onicecandidate = (e) => {
        if (e.candidate) res.pc2.addIceCandidate(e.candidate).catch(() => {});
      };
      res.pc2.onicecandidate = (e) => {
        if (e.candidate) res.pc1.addIceCandidate(e.candidate).catch(() => {});
      };

      const gotTrack = new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('ontrack timeout')), 5000);
        res.pc2.ontrack = (e) => {
          clearTimeout(t);
          resolve(e.streams[0] || new MediaStream([e.track]));
        };
      });

      for (const track of res.msDest.stream.getAudioTracks()) {
        res.pc1.addTrack(track, res.msDest.stream);
      }

      const offer = await res.pc1.createOffer();
      await res.pc1.setLocalDescription(offer);
      await _waitIce(res.pc1);
      if (this._ctx !== ctx) throw new Error('aborted');
      await res.pc2.setRemoteDescription(res.pc1.localDescription);
      const answer = await res.pc2.createAnswer();
      await res.pc2.setLocalDescription(answer);
      await _waitIce(res.pc2);
      if (this._ctx !== ctx) throw new Error('aborted');
      await res.pc1.setRemoteDescription(res.pc2.localDescription);

      const remote = await gotTrack;
      if (this._ctx !== ctx || !this._gainNode) throw new Error('aborted');

      res.audio = document.createElement('audio');
      res.audio.style.display = 'none';
      res.audio.autoplay = true;
      res.audio.srcObject = remote;
      document.body.appendChild(res.audio);
      await res.audio.play();

      if (this._ctx !== ctx || !this._gainNode) throw new Error('aborted');

      // Switch off the direct destination so we never double-play.
      // disconnect() severs ALL connections — restore the analyser tap too.
      this._gainNode.disconnect();
      if (this._analyser) this._gainNode.connect(this._analyser);
      this._gainNode.connect(res.msDest);
      this._msDest = res.msDest;
      this._pc1 = res.pc1;
      this._pc2 = res.pc2;
      this._aecAudio = res.audio;
      this._aecActive = true;
    } catch (err) {
      _disposeAecResources(res);
      if (this._ctx !== ctx) return;
      this._aecFailed = true;
      console.warn('[VoicePlayback] AEC loopback failed, falling back to direct output:', err);
      if (this._gainNode && !this._aecActive) {
        try {
          this._gainNode.disconnect();
          if (this._analyser) this._gainNode.connect(this._analyser);
          this._gainNode.connect(this._ctx.destination);
        } catch (_) {
          // Already wired to destination, or context gone.
        }
      }
    } finally {
      this._aecStarting = false;
    }
  }

  _teardownAec() {
    this._aecActive = false;
    _disposeAecResources({
      pc1: this._pc1,
      pc2: this._pc2,
      audio: this._aecAudio,
      msDest: this._msDest,
    });
    this._pc1 = null;
    this._pc2 = null;
    this._aecAudio = null;
    this._msDest = null;
  }

  enqueue(audioData, caption = null) {
    // audioData is ArrayBuffer (wav or mp3); caption is shown when this
    // buffer actually starts playing (playback-synced subtitle).
    this._ensureContext();
    if (!isWav(audioData)) {
      // A streamed MP3 arrives in ~1 KB pieces that cannot be decoded one by one
      // (each loses frames at its edges): keep them until the sentence ends.
      this._pendingParts.push(new Uint8Array(audioData.slice(0)));
      if (this._pendingCaption == null) this._pendingCaption = caption;
      return Promise.resolve();
    }
    const held = this.flush();
    return this._decode(audioData.slice(0), caption).then(() => held);
  }

  /** Decode and play what is held of a compressed stream (call at the end of a sentence). */
  flush() {
    if (this._pendingParts.length === 0) return Promise.resolve();
    const parts = this._pendingParts;
    const caption = this._pendingCaption;
    this._pendingParts = [];
    this._pendingCaption = null;
    const whole = new Uint8Array(parts.reduce((n, part) => n + part.length, 0));
    let at = 0;
    for (const part of parts) {
      whole.set(part, at);
      at += part.length;
    }
    return this._decode(whole.buffer, caption);
  }

  _decode(data, caption) {
    const generation = this._generation;
    this._decoding++;
    // Decodes run one at a time so chunks keep their order.
    const task = this._decodeChain.then(async () => {
      try {
        if (generation !== this._generation || !this._ctx) return;
        if (this._ctx.state === 'suspended' && !this._paused) {
          await this._ctx.resume();
        }
        const buffer = await this._ctx.decodeAudioData(data);
        // stop() (barge-in) drops what was still decoding
        if (generation !== this._generation) return;
        this._queue.push({ buffer, caption });
        // While paused (barge-in probe) nothing may start — resume() drains.
        if (!this._paused) this._scheduleQueued();
      } catch (err) {
        console.warn('[VoicePlayback] Failed to decode audio:', err);
      } finally {
        if (generation === this._generation) {
          this._decoding--;
          this._maybeFinish();
        }
      }
    });
    this._decodeChain = task;
    return task;
  }

  _scheduleQueued() {
    const ctx = this._ctx;
    if (!ctx) return;
    if (!this._playing && this._queue.length > 0 && _gate && !_gate()) {
      if (!this._gateTimer) {
        this._gateTimer = setTimeout(() => {
          this._gateTimer = 0;
          if (!this._paused) this._scheduleQueued();
        }, GATE_RETRY_MS);
      }
      return;
    }
    while (this._queue.length > 0) {
      const { buffer, caption } = this._queue.shift();
      let startAt = Math.max(this._nextStartTime, ctx.currentTime + START_LEAD_SEC);
      if (_tap) startAt = _tap.place(buffer, startAt, ctx);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this._gainNode);
      source.onended = () => this._sourceEnded(source);
      source.start(startAt);
      this._sources.add(source);
      this._nextStartTime = startAt + buffer.duration;
      if (!this._playing) {
        this._playing = true;
        if (this._onPlaybackStart) this._onPlaybackStart();
      }
      if (caption != null && this._onCaption) {
        const timer = setTimeout(() => {
          this._captionTimers.delete(timer);
          if (this._onCaption) this._onCaption(caption);
        }, Math.max(0, (startAt - ctx.currentTime) * 1000));
        this._captionTimers.add(timer);
      }
    }
  }

  _sourceEnded(source) {
    if (!this._sources.delete(source)) return;
    this._maybeFinish();
  }

  // Ends only when nothing is left: a chunk still decoding or held is part of the same speech.
  _maybeFinish() {
    if (!this._playing || this._sources.size > 0 || this._queue.length > 0) return;
    if (this._decoding > 0 || this._pendingParts.length > 0) return;
    this._finish();
  }

  _finish() {
    this._playing = false;
    if (this._onCaption) this._onCaption(null);
    if (this._onPlaybackEnd) this._onPlaybackEnd();
  }

  _clearCaptionTimers() {
    for (const timer of this._captionTimers) clearTimeout(timer);
    this._captionTimers.clear();
  }

  stop() {
    this._paused = false;
    this._generation++;
    if (_tap) _tap.cancel();
    if (this._ctx && this._ctx.state === 'suspended') {
      this._ctx.resume().catch(() => {});
    }
    this._queue = [];
    this._decoding = 0;
    this._pendingParts = [];
    this._pendingCaption = null;
    clearTimeout(this._gateTimer);
    this._gateTimer = 0;
    this._clearCaptionTimers();
    if (this._onCaption) this._onCaption(null);
    const sources = [...this._sources];
    this._sources.clear();
    for (const source of sources) {
      source.onended = null;
      try {
        source.stop();
      } catch (_) {
        // Ignore if already stopped
      }
    }
    this._nextStartTime = 0;
    const wasPlaying = this._playing;
    this._playing = false;
    // As before (it came from the stopped source's onended): listeners hear that
    // playback ended, after the caller's own clean-up (interrupt() clears its flags first).
    if (wasPlaying) {
      Promise.resolve().then(() => {
        if (!this._playing && this._onPlaybackEnd) this._onPlaybackEnd();
      });
    }
  }

  pause() {
    this._paused = true;
    if (this._ctx && this._ctx.state === 'running') {
      return this._ctx.suspend().catch(() => {});
    }
    return Promise.resolve();
  }

  resume() {
    this._paused = false;
    const kick = () => {
      if (this._queue.length > 0) this._scheduleQueued();
    };
    if (this._ctx && this._ctx.state === 'suspended') {
      return this._ctx.resume().catch(() => {}).then(kick);
    }
    kick();
    return Promise.resolve();
  }

  setVolume(v) {
    this._volume = Math.max(0, Math.min(1, v));
    if (this._gainNode) this._gainNode.gain.value = this._volume;
  }

  get isPlaying() {
    return this._playing;
  }

  get isPaused() {
    return this._paused;
  }

  /**
   * 正規化RMS(0..1) of the currently playing TTS output.
   * Returns 0 when the audio context is not available.
   */
  get rms() {
    if (this._paused || !this._ctx || !this._analyser || this._ctx.state !== "running") return 0;
    const data = new Float32Array(this._analyser.fftSize);
    this._analyser.getFloatTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const raw = Math.sqrt(sum / data.length);
    // Scale so loud speech (raw RMS ~0.15-0.3) reaches the mouth thresholds.
    return Math.min(1, raw * 3);
  }

  // waiting to play: scheduled-to-be, still decoding, or held until the sentence ends
  get queueLength() {
    return this._queue.length + this._decoding + (this._pendingParts.length > 0 ? 1 : 0);
  }

  set onPlaybackStart(fn) {
    this._onPlaybackStart = fn;
  }
  set onPlaybackEnd(fn) {
    this._onPlaybackEnd = fn;
  }
  set onCaption(fn) {
    this._onCaption = fn;
  }

  destroy() {
    this.stop();
    this._teardownAec();
    if (this._ctx) {
      this._ctx.close();
      this._ctx = null;
    }
    this._gainNode = null;
    this._analyser = null;
  }
}

function _waitIce(pc) {
  if (pc.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => {
      pc.removeEventListener('icegatheringstatechange', onChange);
      resolve();
    };
    const t = setTimeout(done, 2000);
    const onChange = () => {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(t);
        done();
      }
    };
    pc.addEventListener('icegatheringstatechange', onChange);
  });
}

function _disposeAecResources(res) {
  if (!res) return;
  if (res.pc1) {
    try { res.pc1.close(); } catch (_) { /* already closed */ }
  }
  if (res.pc2) {
    try { res.pc2.close(); } catch (_) { /* already closed */ }
  }
  if (res.audio) {
    try {
      res.audio.pause();
      res.audio.srcObject = null;
      res.audio.remove();
    } catch (_) { /* already removed */ }
  }
  if (res.msDest) {
    try { res.msDest.disconnect(); } catch (_) { /* already disconnected */ }
    try { res.msDest.stream.getTracks().forEach((t) => t.stop()); } catch (_) { /* no tracks */ }
  }
}
