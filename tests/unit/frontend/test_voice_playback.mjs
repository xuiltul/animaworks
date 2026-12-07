// VoicePlayback: streamed TTS chunks play back to back, in arrival order.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const started = [];
const decoded = [];

class FakeContext {
  constructor() {
    this.currentTime = 10;
    this.state = 'running';
    this.destination = {};
    FakeContext.last = this;
  }
  resume() { return Promise.resolve(); }
  suspend() { return Promise.resolve(); }
  close() { return Promise.resolve(); }
  createGain() { return { gain: { value: 1 }, connect() {}, disconnect() {} }; }
  createAnalyser() { return { fftSize: 512, connect() {}, getFloatTimeDomainData() {} }; }
  // after the 4-byte tag: how long the chunk is (tenths of a second), then how slow its decode is (ms)
  decodeAudioData(data) {
    const bytes = new Uint8Array(data);
    decoded.push(bytes.length);
    const [tenths, delay] = bytes.slice(4);
    return new Promise((resolve) => setTimeout(() => resolve({ duration: tenths / 10, id: tenths }), delay));
  }
  createBufferSource() {
    const source = {
      buffer: null,
      onended: null,
      connect() {},
      start(at) { started.push({ id: this.buffer.id, at }); },
      stop() { this.stopped = true; },
    };
    return source;
  }
}
globalThis.AudioContext = FakeContext;

const { VoicePlayback, setVoiceOutputOverride, setVoicePlaybackGate } = await import(
  '../../../server/static/modules/voice-playback.js'
);
setVoiceOutputOverride({ disableAec: true });

const chunk = (tenths, delayMs) => new Uint8Array([0x52, 0x49, 0x46, 0x46, tenths, delayMs]).buffer; // WAV
const mp3Piece = (bytes) => new Uint8Array(bytes).buffer;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('chunks keep their order and start where the previous one ends', async () => {
  started.length = 0;
  const playback = new VoicePlayback();
  let ends = 0;
  playback.onPlaybackEnd = () => { ends++; };
  // the first chunk decodes slowest; it must still play first
  await Promise.all([playback.enqueue(chunk(8, 30)), playback.enqueue(chunk(10, 0)), playback.enqueue(chunk(5, 5))]);
  assert.deepEqual(started.map((s) => s.id), [8, 10, 5]);
  const [a, b, c] = started.map((s) => s.at);
  assert.ok(a >= 10 && a < 10.2);
  assert.ok(Math.abs(b - (a + 0.8)) < 1e-9);
  assert.ok(Math.abs(c - (b + 1.0)) < 1e-9);
  assert.equal(playback.isPlaying, true);
  assert.equal(ends, 0);
});

test('playback ends once, after the last scheduled chunk', async () => {
  started.length = 0;
  const playback = new VoicePlayback();
  let ends = 0;
  playback.onPlaybackEnd = () => { ends++; };
  await playback.enqueue(chunk(5, 0));
  await playback.enqueue(chunk(5, 0));
  const sources = [...playback._sources];
  sources[0].onended();
  assert.equal(ends, 0);
  sources[1].onended();
  assert.equal(ends, 1);
  assert.equal(playback.isPlaying, false);
});

test('a late chunk after an underrun starts now, not in the past', async () => {
  started.length = 0;
  const playback = new VoicePlayback();
  await playback.enqueue(chunk(5, 0));
  [...playback._sources][0].onended();
  FakeContext.last.currentTime = 20;
  await playback.enqueue(chunk(5, 0));
  assert.ok(started[1].at >= 20);
});

test('stop() drops chunks still decoding and reports the end once', async () => {
  started.length = 0;
  const playback = new VoicePlayback();
  let ends = 0;
  playback.onPlaybackEnd = () => { ends++; };
  await playback.enqueue(chunk(5, 0));
  const late = playback.enqueue(chunk(5, 20));
  playback.stop();
  await late;
  await sleep(0);
  assert.equal(started.length, 1);
  assert.equal(playback.isPlaying, false);
  assert.equal(ends, 1);
});

test('MP3 pieces are held until flush() and decoded as one', async () => {
  started.length = 0;
  decoded.length = 0;
  const playback = new VoicePlayback();
  let caption = null;
  playback.onCaption = (text) => { caption = text; };
  // ID3 / frame bytes: anything that is not a WAV
  await playback.enqueue(mp3Piece([0xff, 0xfb, 0x90, 0x00, 12, 0]), 'はい、さくらです。');
  await playback.enqueue(mp3Piece([1, 2, 3]));
  assert.equal(started.length, 0);
  assert.equal(playback.queueLength, 1);
  await playback.flush();
  assert.deepEqual(decoded, [9]);
  assert.deepEqual(started.map((s) => s.id), [12]);
  await sleep(80);
  assert.equal(caption, 'はい、さくらです。');
  assert.equal(playback.queueLength, 0);
});

test('a closed gate holds the start of a speech until it opens, but never a speech already playing', async () => {
  started.length = 0;
  let open = false;
  let asked = 0;
  setVoicePlaybackGate(() => { asked++; return open; });
  try {
    const playback = new VoicePlayback();
    await playback.enqueue(chunk(5, 0));
    assert.deepEqual(started, []);
    assert.equal(playback.isPlaying, false);
    assert.equal(playback.queueLength, 1);
    await sleep(400);
    assert.ok(asked >= 2, 'asked again while closed');
    assert.deepEqual(started, []);
    open = true;
    await sleep(250);
    assert.deepEqual(started.map((s) => s.id), [5]);
    assert.equal(playback.isPlaying, true);
    // someone starts talking mid-speech: the rest of it is not held
    open = false;
    await playback.enqueue(chunk(7, 0));
    assert.deepEqual(started.map((s) => s.id), [5, 7]);
    // stop() while held drops the queue and the retry
    for (const source of [...playback._sources]) source.onended();
    await playback.enqueue(chunk(9, 0));
    playback.stop();
    open = true;
    await sleep(250);
    assert.deepEqual(started.map((s) => s.id), [5, 7]);
  } finally {
    setVoicePlaybackGate(null);
  }
});
