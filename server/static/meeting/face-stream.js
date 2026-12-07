// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// A face made from the voice (meeting bridge, ?face=flashhead).
//
// A GPU server (anima-face: an idle loop whose mouth is redrawn while the voice
// is heard, or SoulX-FlashHead) turns each "window" of the voice (24 frames =
// 0.96 s) into that window's frames. The page sends every window
// shortly before it is due (silence too, so the face keeps moving between
// replies) and draws the frames on the audio clock, so the lips match what is
// heard. To have a reply's frames ready when it is heard, its voice starts a
// little later (about 1.5 s): VoicePlayback asks place() where each buffer
// starts (see setVoicePlaybackTap), and the voice is written into the windows
// before they are sent.
//
// Until frames come, and whenever they stop for a second, onLive(false): the
// page shows its drawn picture again and the voice is not delayed.
//
// Wire format (see anima-face's face_server.py):
//   server -> page, text:   {"type": "hello", fps, frames_per_window, samples_per_window, sample_rate, width, height}
//   page -> server, binary: [uint32 window][int16 x samples_per_window]  (16 kHz, little-endian)
//   server -> page, binary: [uint32 window][uint16 frames][uint16 ms][uint32 length x frames][JPEG ...]

const RECONNECT_MS = 3000;
const STALL_MS = 1000;

/**
 * @param {object} o
 * @param {string} o.url        ws://host:port/
 * @param {string} o.token
 * @param {HTMLCanvasElement} o.canvas
 * @param {(…parts: any[]) => void} [o.log]
 * @param {(live: boolean) => void} [o.onLive]
 * @param {number} [o.lead]     seconds before a window starts that it is sent (the server takes ~0.55 s)
 * @param {number} [o.pre]      extra seconds a reply waits, so the rest of its voice arrives before its window is sent
 * @param {number} [o.advance]  draw this many seconds ahead of the voice (the camera path is slower than the sound)
 */
export function createFaceStream({ url, token, canvas, log = () => {}, onLive = () => {},
  lead = 0.85, pre = 0.35, advance = 0.12 }) {
  const draw2d = canvas.getContext('2d');
  let ws = null;
  let hello = null;
  let W = 0.96;
  let closed = false;
  let reconnectTimer = 0;
  let ctx = null;
  // window k starts at t0 + (k - k0) * W on ctx's clock (a new clock or a new connection starts a new epoch)
  let t0 = 0;
  let k0 = 0;
  let nextSend = 0;
  const voiceOf = new Map(); // window -> Float32Array (16 kHz), not sent yet
  const framesOf = new Map(); // window -> { blobs, bitmaps, decoding }
  let live = false;
  let lastDrawn = -1;
  let lastDrawAt = 0;
  const stats = { sent: 0, received: 0, skipped: 0, late: 0, lateVoice: 0, ms: 0 };

  const wt = (k) => t0 + (k - k0) * W;

  function setLive(value) {
    if (value === live) return;
    live = value;
    log(`face: ${live ? 'live' : 'not live'}`);
    onLive(live);
  }

  function rebase() {
    if (!hello || !ctx) return;
    k0 = nextSend;
    t0 = ctx.currentTime + lead + 0.05;
    voiceOf.clear();
    for (const f of framesOf.values()) closeFrames(f);
    framesOf.clear();
    lastDrawn = -1;
  }

  function closeFrames(f) {
    if (f.bitmaps) for (const b of f.bitmaps) b.close();
  }

  function connect() {
    if (closed) return;
    const socket = new WebSocket(`${url}${url.includes('?') ? '&' : '?'}token=${encodeURIComponent(token)}`);
    socket.binaryType = 'arraybuffer';
    ws = socket;
    socket.onmessage = (event) => {
      if (typeof event.data === 'string') {
        const msg = JSON.parse(event.data);
        if (msg.type !== 'hello') return;
        hello = msg;
        W = msg.frames_per_window / msg.fps;
        canvas.width = msg.width;
        canvas.height = msg.height;
        log(`face: connected (${msg.model}, ${msg.window_ms} ms a window)`);
        rebase();
        return;
      }
      receive(event.data);
    };
    socket.onclose = (event) => {
      if (ws !== socket) return;
      ws = null;
      hello = null;
      setLive(false);
      // 4000: another page took the face (the server keeps the newest). Trying again would take it back
      // and the two would swap every few seconds.
      if (event.code === 4000) {
        log('face: another page took the face server; this page keeps its drawn picture');
        return;
      }
      if (!closed) log(`face: disconnected (${event.code})`);
      if (!closed) reconnectTimer = setTimeout(connect, RECONNECT_MS);
    };
  }

  function receive(data) {
    const view = new DataView(data);
    const k = view.getUint32(0, true);
    const count = view.getUint16(4, true);
    stats.ms = view.getUint16(6, true) || stats.ms;
    if (count === 0) {
      stats.skipped++;
      return;
    }
    stats.received++;
    if (k < k0 || !ctx) return; // an earlier epoch
    if (audibleTime() + advance > wt(k + 1)) {
      stats.late++;
      return;
    }
    const blobs = [];
    let at = 8 + 4 * count;
    for (let i = 0; i < count; i++) {
      const length = view.getUint32(8 + 4 * i, true);
      blobs.push(new Blob([new Uint8Array(data, at, length)], { type: 'image/jpeg' }));
      at += length;
    }
    framesOf.set(k, { blobs, bitmaps: null, decoding: false });
  }

  function decode(k) {
    const f = framesOf.get(k);
    if (!f || f.bitmaps || f.decoding) return;
    f.decoding = true;
    Promise.all(f.blobs.map((b) => createImageBitmap(b))).then((bitmaps) => {
      if (framesOf.get(k) === f) f.bitmaps = bitmaps;
      else for (const b of bitmaps) b.close();
    }).catch((err) => log('face: decode failed', err.message));
  }

  // the context time being heard now
  function audibleTime() {
    if (!ctx) return 0;
    const ts = ctx.getOutputTimestamp ? ctx.getOutputTimestamp() : null;
    if (ts && ts.contextTime > 0) return ts.contextTime + (performance.now() - ts.performanceTime) / 1000;
    return ctx.currentTime - (ctx.outputLatency || ctx.baseLatency || 0);
  }

  function send(k) {
    const samples = hello.samples_per_window;
    const voice = voiceOf.get(k);
    voiceOf.delete(k);
    const message = new ArrayBuffer(4 + samples * 2);
    new DataView(message).setUint32(0, k, true);
    if (voice) {
      const pcm = new Int16Array(message, 4, samples);
      for (let i = 0; i < samples; i++) pcm[i] = Math.max(-32768, Math.min(32767, Math.round(voice[i] * 32767)));
    }
    ws.send(message);
    stats.sent++;
  }

  // Every 20 ms: send what is due. Never early: the server takes a queue of windows as a sign it is
  // behind (and skips the frames of the older ones).
  const sender = setInterval(() => {
    if (!ws || ws.readyState !== WebSocket.OPEN || !hello || !ctx || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    if (wt(nextSend) - lead < now - W) {
      // stalled (the page or the machine was busy): skip to the present
      const k = k0 + Math.ceil((now + lead - t0) / W);
      for (const key of voiceOf.keys()) if (key < k) voiceOf.delete(key);
      nextSend = k;
    }
    while (wt(nextSend) - lead <= now) {
      send(nextSend);
      nextSend++;
    }
  }, 20);

  // Every frame: draw the frame for what is being heard.
  let raf = 0;
  const render = () => {
    raf = requestAnimationFrame(render);
    if (!hello || !ctx || ctx.state !== 'running') {
      if (live && performance.now() - lastDrawAt > STALL_MS) setLive(false);
      return;
    }
    const t = audibleTime() + advance;
    const g = Math.floor((t - t0) * hello.fps);
    if (g >= 0) {
      const k = k0 + Math.floor(g / hello.frames_per_window);
      const i = g % hello.frames_per_window;
      decode(k);
      decode(k + 1);
      const f = framesOf.get(k);
      if (f && f.bitmaps) {
        const key = k * 1000 + i;
        if (key !== lastDrawn) {
          draw2d.drawImage(f.bitmaps[i], 0, 0, canvas.width, canvas.height);
          lastDrawn = key;
        }
        lastDrawAt = performance.now();
        setLive(true);
      }
      for (const [key, old] of framesOf) {
        if (key < k) {
          closeFrames(old);
          framesOf.delete(key);
        }
      }
    }
    if (live && performance.now() - lastDrawAt > STALL_MS) setLive(false);
  };
  raf = requestAnimationFrame(render);

  // Write a buffer's voice (resampled to 16 kHz, channels mixed) into the windows it falls in.
  function write(buffer, at) {
    const rate = hello.sample_rate;
    const samples = hello.samples_per_window;
    const ratio = buffer.sampleRate / rate;
    const channels = [];
    for (let c = 0; c < buffer.numberOfChannels; c++) channels.push(buffer.getChannelData(c));
    const count = Math.floor(buffer.length / ratio);
    const first = Math.round((at - t0) * rate);
    for (let j = 0; j < count; j++) {
      const g = first + j;
      const k = k0 + Math.floor(g / samples);
      if (k < nextSend) {
        stats.lateVoice++;
        continue;
      }
      let window = voiceOf.get(k);
      if (!window) {
        window = new Float32Array(samples);
        voiceOf.set(k, window);
      }
      // box filter: the mean of the source samples that fall in this output sample
      const from = Math.floor(j * ratio);
      const to = Math.max(from + 1, Math.floor((j + 1) * ratio));
      let sum = 0;
      for (const data of channels) for (let s = from; s < to; s++) sum += data[s] || 0;
      window[((g % samples) + samples) % samples] += sum / ((to - from) * channels.length);
    }
  }

  connect();

  return {
    // VoicePlayback: a new AudioContext (the face runs on its clock)
    attach(audioContext) {
      if (audioContext === ctx) return;
      ctx = audioContext;
      rebase();
    },
    // VoicePlayback: where this buffer starts (later than asked, so the face for it is ready)
    place(buffer, startAt, audioContext) {
      this.attach(audioContext);
      if (!live || !hello) return startAt;
      const now = ctx.currentTime;
      let at = startAt;
      // The voice was idle: start at the first window still open long enough for the rest of the reply
      // to arrive. A continuation keeps its place (if its window has gone, that part only lacks lips).
      if (at < now + 0.1) at = wt(Math.max(nextSend, k0 + Math.ceil((now + lead + pre - t0) / W)));
      write(buffer, at);
      return at;
    },
    // VoicePlayback.stop(): the voice not yet sent will not be heard
    cancel() {
      voiceOf.clear();
    },
    get live() {
      return live;
    },
    state() {
      return { connected: Boolean(hello), live, ...stats };
    },
    close() {
      closed = true;
      clearTimeout(reconnectTimer);
      clearInterval(sender);
      cancelAnimationFrame(raf);
      if (ws) ws.close();
      ws = null;
      setLive(false);
    },
  };
}

