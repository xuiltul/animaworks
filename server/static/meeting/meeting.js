// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// Meeting bridge page: an Anima attends a video meeting.
//
// Run this page in a browser next to the meeting client and route audio
// through two virtual cables:
//   meeting speaker -> cable A -> this page's mic   (?mic=<label part>)
//   this page's output -> cable B -> meeting mic    (?speaker=<label part>)
// Capture the window as the meeting camera (e.g. OBS virtual camera).
// The picture moves like the chat call screen: blinks, breathing, lip-sync, a
// blurred backdrop, and (with no pointer to follow) glances of its own.
//
// Query: anima (required), title, meeting_id, mic, speaker, chunk_seconds, debug=1.
// The Anima's name, wake words, voice and picture come from its own meeting.json
// (animas/<name>/meeting.json); these override them for one meeting:
//        display_name, wake (comma list), keyterms (comma list),
//        tts + voice (TTS engine and voice, e.g. gemini / Leda),
//        look=realistic (the realistic picture instead of the anime one)
// control + control_token: an endpoint for the meeting client's buttons (see
//        meeting-control.js). With one, the page waits until the client is in
//        the meeting before it connects (so the greeting is heard) and unmutes
//        the client before every reply.
// face=loop|flashhead + face_url + face_token: the face is video from a GPU
//        server (see face-stream.js): loop plays an idle loop (blinks, breath,
//        a little head motion) and redraws only the mouth while the Anima
//        speaks; flashhead makes every frame from the voice. Replies start
//        ~1.5 s later so their lips are ready. The drawn picture stays underneath and shows
//        whenever that video is not coming. face_lead, face_pre, face_advance
//        (seconds) tune its timing. Without face, the page is as before.
// The Anima does not talk over people: its voice (the greeting, 「はい」, a reply)
//        starts only after the meeting has been quiet for quiet_ms (default 1000);
//        once started, a speech is not cut. A stuck speech detector cannot silence
//        it for good: after quiet_max seconds of waiting (default 60) it speaks.

import { basePath } from '/shared/base-path.js';
import { createMeetingControl } from './meeting-control.js';
import { createFaceStream } from './face-stream.js';
import { createBoardLink } from './board-link.js';
import { VoiceManager } from '../modules/voice.js';
import { setVoiceInputOverride } from '../modules/voice-mic.js';
import { setVoiceOutputOverride, setVoicePlaybackGate, setVoicePlaybackTap } from '../modules/voice-playback.js';
import { BustupAnimator } from '../pages/chat/bustup-animator.js';
import { assetUrl, bustupExpressionCandidates } from '../modules/avatar-resolver.js';

const q = new URLSearchParams(location.search);
const anima = q.get('anima') || '';
const $ = (id) => document.getElementById(id);
const EXPRESSIONS = new Set(['neutral', 'smile', 'laugh', 'troubled', 'surprised', 'thinking', 'embarrassed']);

if (q.get('debug') === '1') document.body.classList.add('debug');

function log(...parts) {
  const line = `${new Date().toLocaleTimeString()} ${parts.join(' ')}`;
  console.log('[meeting]', line);
  const el = $('debug');
  el.textContent = `${line}\n${el.textContent}`.slice(0, 8000);
}

function setState(state, label) {
  const el = $('state');
  el.dataset.s = state;
  el.textContent = label;
  $('stage').dataset.s = state;
}

// The tile is small: show the end of long text.
function tail(text, max) {
  const value = String(text || '').trim();
  return value.length > max ? `…${value.slice(-max)}` : value;
}

// A caption is the sentence being spoken; a very long one shows its beginning.
function head(text, max) {
  const value = String(text || '').trim();
  return value.length > max ? `${value.slice(0, max)}…` : value;
}

const fold = (text) => String(text || '').normalize('NFKC').toLowerCase().replace(/\s+/g, '');
let WAKE = (q.get('wake') || q.get('display_name') || anima).split(',').map(fold).filter(Boolean);
// words that contain a wake word but are not a call (another person's name: 桜井 for さくら)
let WAKE_EXCLUDE = [];
const isCall = (text) => {
  let folded = fold(text);
  for (const word of WAKE_EXCLUDE) folded = folded.split(word).join('\0');
  return WAKE.some((w) => folded.includes(w));
};

// The Anima's meeting.json, as the server reads it ({} when it cannot be read).
async function loadProfile() {
  try {
    const res = await fetch(`${basePath}/api/voice/meeting-profile/${encodeURIComponent(anima)}`);
    return res.ok ? await res.json() : {};
  } catch {
    return {};
  }
}

function applyProfile(profile) {
  if (!q.get('wake') && !q.get('display_name') && Array.isArray(profile.wake_words) && profile.wake_words.length) {
    WAKE = profile.wake_words.map(fold).filter(Boolean);
  }
  if (Array.isArray(profile.wake_exclude)) {
    WAKE_EXCLUDE = profile.wake_exclude.map(fold).filter(Boolean).sort((a, b) => b.length - a.length);
  }
  // avatar-resolver and the animator pick their files by this body class.
  const look = (q.get('look') || profile.look || '').toLowerCase();
  document.body.classList.toggle('mode-realistic', look === 'realistic');
}

function cleanText(text) {
  return String(text || '')
    .replace(/\[[a-z_]+\]/gi, '')
    .replace(/<[^>]+>/g, '')
    .trim();
}

async function pickDevice(kind, part) {
  if (!part) return null;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const wanted = part.toLowerCase();
  const found = devices.find((d) => d.kind === kind && d.label.toLowerCase().includes(wanted));
  log(`${kind}: "${part}" ->`, found ? `${found.label}` : 'not found');
  if (!found) {
    log('available:', devices.filter((d) => d.kind === kind).map((d) => d.label).join(' | '));
  }
  return found || null;
}

async function setupDevices() {
  // Labels are only visible after a permission grant.
  const probe = await navigator.mediaDevices.getUserMedia({ audio: true });
  probe.getTracks().forEach((track) => track.stop());
  const mic = await pickDevice('audioinput', q.get('mic'));
  const speaker = await pickDevice('audiooutput', q.get('speaker'));
  // The meeting's sound never contains our own voice (the meeting client does
  // not play back its own microphone), so listen while speaking.
  setVoiceInputOverride({ deviceId: mic?.deviceId || '', duplex: true });
  setVoiceOutputOverride({ sinkId: speaker?.deviceId || '', disableAec: true });
}

async function start() {
  document.body.classList.remove('needs-start');
  if (!anima) {
    setState('offline', 'anima が指定されていません');
    return;
  }
  applyProfile(await loadProfile());

  const portrait = assetUrl(anima, bustupExpressionCandidates('neutral')[0], 'C');
  $('backdrop').style.backgroundImage = `url("${portrait.replace(/"/g, '%22')}")`;
  const animator = new BustupAnimator($('avatar'), anima, 'C', { idleGaze: true });
  // The meeting client shows the name; the picture stays neutral between replies.
  animator.setExpression('neutral');

  try {
    await setupDevices();
  } catch (err) {
    log('device setup failed:', err.message);
    setState('offline', 'マイクを使えません');
    return;
  }

  const control = createMeetingControl({ url: q.get('control'), token: q.get('control_token'), log });
  // Before the VoiceManager: its playback runs on the face's clock from the start.
  const face = ['loop', 'flashhead'].includes(q.get('face')) && q.get('face_url') ? createFaceStream({
    url: q.get('face_url'), token: q.get('face_token') || '', canvas: $('face'), log,
    onLive: (on) => document.body.classList.toggle('face-live', on),
    ...Object.fromEntries(['lead', 'pre', 'advance'].filter((k) => q.get(`face_${k}`) !== null)
      .map((k) => [k, Number(q.get(`face_${k}`))])),
  }) : null;
  if (face) setVoicePlaybackTap(face);
  window.__meetingFace = face;
  const voice = new VoiceManager();
  // Speak only into a pause (see the top of this file).
  const quietMs = Math.max(0, Number(q.get('quiet_ms') ?? 1000) || 0);
  const quietMaxMs = Math.max(1, Number(q.get('quiet_max') ?? 60) || 60) * 1000;
  let heldSince = 0;
  setVoicePlaybackGate(() => {
    if (voice.msSinceSpeech >= quietMs || (heldSince && Date.now() - heldSince > quietMaxMs)) {
      if (heldSince) {
        log(`speaking after waiting ${((Date.now() - heldSince) / 1000).toFixed(1)} s for a pause`);
        setState('speaking', '話しています');
      }
      heldSince = 0;
      return true;
    }
    if (!heldSince) {
      heldSince = Date.now();
      log('someone is talking: waiting for a pause before speaking');
      setState('thinking', '話の切れ目を待っています');
    }
    return false;
  });
  // An attendee keeps trying: the server continues the same meeting when the
  // bridge comes back with the same meeting_id (e.g. after a server restart).
  voice._maxReconnectAttempts = Number.POSITIVE_INFINITY;
  // A reply's emotion shows while it is spoken; a few seconds after, the face is neutral again.
  let restTimer = 0;
  const rest = () => {
    clearTimeout(restTimer);
    restTimer = setTimeout(() => {
      if (!voice.isTTSPlaying) animator.setExpression('neutral');
    }, 3000);
  };
  const showEmotion = (emotion) => {
    if (!EXPRESSIONS.has(String(emotion))) return;
    clearTimeout(restTimer);
    animator.setExpression(emotion);
    if (!voice.isTTSPlaying) rest();
  };
  let lastHeard = '';
  let lastCalled = '';
  let clearTimer = 0;
  let thinkingSince = 0;
  // from her 「はい」 (or the reply's start) until the reply's own voice: she is thinking
  let awaitingReply = false;
  // she has left the meeting (asked to): the page has hung up for good
  let left = false;
  const showThinking = () => {
    setState('thinking', '考えています');
    animator.setExpression('thinking');
  };
  voice.on('connected', () => {
    setState('listening', '聞いています');
    log('connected');
  });
  voice.on('disconnected', ({ code } = {}) => {
    if (left) return;
    setState('offline', '切断（再接続中）');
    animator.stopLipsync();
    log('disconnected', code);
  });
  voice.on('error', ({ message } = {}) => log('error:', message));
  voice.on('status', ({ state } = {}) => log('status:', state));
  voice.on('transcript', ({ text } = {}) => {
    log('heard:', text);
    lastHeard = text || '';
    if (isCall(text)) lastCalled = lastHeard;
  });
  const backToListening = () => {
    setState('listening', '聞いています');
    clearTimeout(clearTimer);
    clearTimer = setTimeout(() => {
      if (voice.isTTSPlaying) return;
      $('caption').textContent = '';
      $('heard').textContent = '';
    }, 6000);
  };
  const called = () => {
    clearTimeout(clearTimer);
    clearTimeout(restTimer);
    if (!thinkingSince) thinkingSince = Date.now();
    awaitingReply = true;
    const asked = lastCalled || lastHeard;
    lastCalled = '';
    if (asked) $('heard').textContent = `「${tail(asked, 34)}」`;
    control.ensureUnmuted();
  };
  voice.on('responseStart', () => {
    called();
    $('caption').textContent = '';
    if (!voice.isTTSPlaying) showThinking();
  });
  // Subtitles follow the voice: each sentence appears when its audio starts
  // (the reply text arrives much faster than it is spoken).
  voice.on('caption', ({ text } = {}) => {
    if (text) $('caption').textContent = head(cleanText(text), 80);
  });
  voice.on('ttsStart', ({ ack } = {}) => {
    if (ack) {
      // 「はい」: then she thinks (the reply follows)
      called();
    } else {
      awaitingReply = false;
      thinkingSince = 0;
    }
    control.ensureUnmuted();
    setState('speaking', '話しています');
    if (animator.expression === 'thinking') animator.setExpression('neutral');
    animator.startLipsync(() => voice.ttsRMS);
  });
  voice.on('playbackEnd', () => {
    animator.stopLipsync();
    if (awaitingReply) {
      showThinking();
      return;
    }
    rest();
    backToListening();
  });
  voice.on('responseDone', ({ emotion } = {}) => {
    awaitingReply = false;
    showEmotion(emotion);
    if (!voice.isTTSPlaying) {
      thinkingSince = 0;
      backToListening();
      rest();
    }
  });
  // A reply that never comes (error, dropped turn) does not leave her "thinking" forever.
  setInterval(() => {
    if (thinkingSince && Date.now() - thinkingSince > 90000 && !voice.isTTSPlaying) {
      thinkingSince = 0;
      awaitingReply = false;
      backToListening();
      rest();
    }
  }, 5000);
  voice.on('emotion', ({ emotion } = {}) => showEmotion(emotion));

  if (control.enabled) {
    setState('waiting', '会議に入るのを待っています');
    const inMeeting = await control.waitForMeeting();
    log(inMeeting ? 'the meeting client is in the meeting' : 'not waiting for the meeting client');
    await control.ensureUnmuted(0);
  }

  // When called, the server asks for the meeting screen; the control takes the picture.
  voice.on('meetingScreenRequest', async ({ id } = {}) => {
    const shot = await control.screen();
    voice.sendMessage({ type: 'meeting_screen', id, ...shot });
    log(shot.data ? `sent the meeting screen (${Math.round(shot.data.length / 1024)} KB)` : `no meeting screen: ${shot.error}`);
  });
  // The Anima writes in the meeting chat (numbers, links): the control types it into Zoom's chat.
  voice.on('meetingChat', async ({ id, text } = {}) => {
    const result = await control.chat(text);
    voice.sendMessage({ type: 'meeting_chat_result', id, ...result });
    log(result.posted ? `wrote in the meeting chat (${String(text || '').length} chars)` : `meeting chat failed: ${result.error}`);
  });
  // The Anima writes on its board (Markdown): the board window (opened by the controller, titled
  // ?board=…) shows it, and the control shares that window in the meeting; "" stops sharing.
  const boardTitle = q.get('board') || '';
  const board = boardTitle && control.enabled ? createBoardLink() : null;
  voice.on('meetingBoard', async ({ id, text } = {}) => {
    const result = await showBoard(String(text ?? ''));
    voice.sendMessage({ type: 'meeting_board_result', id, ...result });
    log(result.ok ? `board ${text ? 'shown' : 'taken down'}` : `board failed: ${result.error}`);
  });
  async function showBoard(text) {
    if (!board) return { ok: false, shared: false, error: 'no board' };
    const shown = await board.show(text);
    if (!text.trim()) {
      const stopped = await control.stopShare();
      return stopped.stopped ? { ok: true, shared: false } : { ok: false, shared: true, error: stopped.error };
    }
    if (!shown) return { ok: false, shared: false, error: 'the board window does not answer' };
    const shared = await control.share(boardTitle);
    return shared.shared ? { ok: true, shared: true } : { ok: false, shared: false, error: shared.error };
  }
  // The Anima was asked to leave: leave once its reply has ended and its voice has been heard,
  // then tell the server (it ends the meeting now instead of waiting for a reconnect).
  let replying = false;
  let leaving = null;
  const LEAVE_MAX_WAIT_MS = 60000;
  const maybeLeave = async (force = false) => {
    if (!leaving || leaving.started) return;
    if (!force && (replying || voice.isTTSPlaying)) return;
    leaving.started = true;
    clearTimeout(leaving.timer);
    const result = await control.leave();
    if (!result.left) {
      log('could not leave the meeting:', result.error);
      leaving = null;
      return;
    }
    log('left the meeting');
    left = true;
    // the socket sends what is queued before it closes
    voice.sendMessage({ type: 'meeting_left' });
    voice.disconnect();
    if (face) face.close();
    animator.stopLipsync();
    setState('offline', '退出しました');
  };
  voice.on('responseStart', () => { replying = true; });
  voice.on('responseDone', () => { replying = false; maybeLeave(); });
  voice.on('playbackEnd', () => maybeLeave());
  voice.on('meetingLeave', ({ id } = {}) => {
    if (!control.enabled) {
      voice.sendMessage({ type: 'meeting_leave_result', id, leaving: false, error: 'no meeting control' });
      return;
    }
    voice.sendMessage({ type: 'meeting_leave_result', id, leaving: true });
    if (leaving) return;
    log('leaving the meeting once the reply has been spoken');
    leaving = { started: false, timer: setTimeout(() => maybeLeave(true), LEAVE_MAX_WAIT_MS) };
    maybeLeave();
  });
  // Who is in the meeting and whose microphone is on: sent when it changes (and now and then),
  // so the server can name who spoke when only one microphone was on.
  if (control.enabled) {
    let lastRoster = '';
    let lastRosterAt = 0;
    voice.on('connected', () => { lastRoster = ''; });
    setInterval(async () => {
      if (!voice.isConnected) return;
      const participants = await control.participants();
      if (!participants) return;
      const roster = JSON.stringify(participants);
      if (roster === lastRoster && Date.now() - lastRosterAt < 30000) return;
      lastRoster = roster;
      lastRosterAt = Date.now();
      voice.sendMessage({ type: 'meeting_participants', participants });
    }, 2000);
  }

  const params = { mode: 'meeting' };
  if (control.enabled) params.screen = '1';
  if (board) params.board = '1';
  for (const key of ['display_name', 'wake', 'title', 'meeting_id', 'keyterms', 'chunk_seconds', 'tts', 'voice']) {
    if (q.get(key)) params[key] = q.get(key);
  }
  try {
    await voice.connect(anima, params);
  } catch (err) {
    log('connect failed:', err.message);
    setState('offline', '接続できません');
    return;
  }
  voice.setMode('vad');
  window.__meetingVoice = voice;
  window.__meetingAnimator = animator;
}

// Autoplay needs a user gesture unless the browser runs with
// --autoplay-policy=no-user-gesture-required.
const probeCtx = new AudioContext();
if (probeCtx.state === 'running') {
  probeCtx.close();
  start();
} else {
  probeCtx.close();
  document.body.classList.add('needs-start');
  $('start').addEventListener('click', () => start(), { once: true });
}
