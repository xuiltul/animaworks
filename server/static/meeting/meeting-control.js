// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// The meeting client's own buttons, through a control endpoint that whoever
// launched the bridge provides (?control=<url>&control_token=<token>): for
// example a helper that reads and presses Zoom's mute item on the same machine.
//
//   GET  <control>/state   -> { meeting: bool, muted: bool|null, ... }
//   POST <control>/unmute  -> unmutes only when muted (the helper reads the state first)
//   GET  <control>/screen  -> { media_type, data } a picture of the meeting window (base64)
//   GET  <control>/participants -> { participants: [{ name, muted }] } as the meeting window shows them
//   POST <control>/chat?text=…  -> { posted } writes in the meeting chat
//   POST <control>/leave        -> { left } leaves the meeting (the helper quits the meeting client)
//   POST <control>/share?title=… -> { shared } shares the window with that title (the board)
//   POST <control>/share-stop   -> { stopped } stops sharing
//   POST <control>/board (body: Markdown) -> { shown } puts it on the board window, where the helper opened
//                                 that window in a browser of its own (?board_via=control)
//
// Without a control endpoint every call is a no-op: the attendee's microphone
// is then left to the people in the meeting.

export function createMeetingControl({
  url,
  token,
  fetchImpl = globalThis.fetch,
  now = () => Date.now(),
  sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  log = () => {},
} = {}) {
  const base = String(url || '').replace(/\/+$/, '');
  let lastUnmute = Number.NEGATIVE_INFINITY;
  let pending = null;

  async function call(method, path, send) {
    try {
      const res = await fetchImpl(`${base}${path}`, {
        method,
        headers: { 'X-Anima-Meeting-Token': token || '' },
        ...(send === undefined ? {} : { body: send }),
      });
      const body = await res.json().catch(() => ({}));
      return { ...body, ok: res.ok, status: res.status };
    } catch (err) {
      return { ok: false, status: 0, error: String(err?.message || err) };
    }
  }

  return {
    enabled: Boolean(base),

    state() {
      return base ? call('GET', '/state') : Promise.resolve(null);
    },

    // Before speaking: unmute if muted. Repeated calls within minGapMs share
    // one request (a reply calls this when it starts and when its voice starts).
    ensureUnmuted(minGapMs = 3000) {
      if (!base) return Promise.resolve(null);
      if (pending) return pending;
      if (now() - lastUnmute < minGapMs) return Promise.resolve(null);
      lastUnmute = now();
      pending = call('POST', '/unmute').then((result) => {
        pending = null;
        if (!result.ok) log('unmute failed:', result.status, result.error || '');
        else if (result.changed) log('unmuted the meeting microphone');
        return result;
      });
      return pending;
    },

    // A picture of the meeting window now: { media_type, data } or { error }.
    async screen() {
      if (!base) return { error: 'no meeting control' };
      const result = await call('GET', '/screen');
      if (!result.ok || !result.data || !result.media_type) {
        return { error: result.error || `screen: ${result.status}` };
      }
      return { media_type: result.media_type, data: result.data };
    },

    // Who is in the meeting and whose microphone is on: [{ name, muted }], or null when unknown.
    async participants() {
      if (!base) return null;
      const result = await call('GET', '/participants');
      return result.ok && Array.isArray(result.participants) ? result.participants : null;
    },

    // Write in the meeting chat: { posted: true } or { posted: false, error }.
    async chat(text) {
      if (!base) return { posted: false, error: 'no meeting control' };
      const result = await call('POST', `/chat?text=${encodeURIComponent(String(text || ''))}`);
      if (result.ok && result.posted) return { posted: true };
      return { posted: false, error: result.error || `chat: ${result.status}` };
    },

    // Share the window with this title in the meeting: { shared: true } or { shared: false, error }.
    async share(title) {
      if (!base) return { shared: false, error: 'no meeting control' };
      const result = await call('POST', `/share?title=${encodeURIComponent(String(title || ''))}`);
      if (result.ok && result.shared) return { shared: true };
      return { shared: false, error: result.error || `share: ${result.status}` };
    },

    // Put the Markdown on the board window through the helper: true once it is shown.
    async board(text) {
      if (!base) return false;
      const result = await call('POST', '/board', String(text ?? ''));
      return Boolean(result.ok && result.shown);
    },

    // Stop sharing: { stopped: true } or { stopped: false, error }.
    async stopShare() {
      if (!base) return { stopped: false, error: 'no meeting control' };
      const result = await call('POST', '/share-stop');
      if (result.ok && result.stopped) return { stopped: true };
      return { stopped: false, error: result.error || `share-stop: ${result.status}` };
    },

    // Leave the meeting: { left: true } (also when the client is not running) or { left: false, error }.
    async leave() {
      if (!base) return { left: false, error: 'no meeting control' };
      const result = await call('POST', '/leave');
      if (result.ok && (result.left || result.zoom === false)) return { left: true };
      return { left: false, error: result.error || `leave: ${result.status}` };
    },

    // Wait until the meeting client is in the meeting, so the first words
    // (the greeting) are heard. Resolves false without waiting when the control
    // cannot tell (no permission, unreachable), and after timeoutMs.
    async waitForMeeting({ timeoutMs = 300000, intervalMs = 2000, onWait = () => {} } = {}) {
      if (!base) return true;
      const until = now() + timeoutMs;
      while (now() < until) {
        const state = await call('GET', '/state');
        if (!state.ok) {
          log('meeting control unavailable:', state.status, state.error || '');
          return false;
        }
        if (state.meeting) return true;
        onWait(state);
        await sleep(intervalMs);
      }
      return false;
    },
  };
}
