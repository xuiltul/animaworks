// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// The board an Anima shows in a meeting. The bridge page (meeting.html) passes
// the Anima's Markdown to the board window (meeting-board.html, opened by whoever
// launched the bridge and shared in the meeting) over a BroadcastChannel:
//
//   bridge → board  { type: 'board', text, seq }   show this (the whole board; '' empties it)
//   board → bridge  { type: 'board-shown', seq }   shown
//   board → bridge  { type: 'board-hello' }        the board window (re)opened: send the board again

export const BOARD_CHANNEL = 'animaworks-meeting-board';

// The bridge page's side. show(text) resolves true once the board window has shown it,
// false when no board window answers within timeoutMs.
export function createBoardLink({
  channel = new BroadcastChannel(BOARD_CHANNEL),
  timeoutMs = 3000,
  setTimer = (fn, ms) => setTimeout(fn, ms),
} = {}) {
  let latest = '';
  let seq = 0;
  const waiting = new Map();
  channel.onmessage = ({ data } = {}) => {
    if (data?.type === 'board-hello') {
      channel.postMessage({ type: 'board', text: latest, seq: 0 });
    } else if (data?.type === 'board-shown') {
      const done = waiting.get(data.seq);
      if (done) {
        waiting.delete(data.seq);
        done(true);
      }
    }
  };
  return {
    get text() {
      return latest;
    },
    show(text) {
      latest = String(text ?? '');
      seq += 1;
      const n = seq;
      return new Promise((resolve) => {
        waiting.set(n, resolve);
        setTimer(() => {
          if (waiting.delete(n)) resolve(false);
        }, timeoutMs);
        channel.postMessage({ type: 'board', text: latest, seq: n });
      });
    },
  };
}
