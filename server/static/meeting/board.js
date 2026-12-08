// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// The board window (meeting-board.html?title=…): shows the Markdown the bridge
// page passes over the board channel, scaled to fit, for the meeting's screen
// share. The window's title is how the meeting client's share picker finds it.
//   ?title=  the window title (default "Board")
//   ?x= ?y= ?w= ?h=  where to put the window (default 0, 40, 1280 × 748, like the bridge window)

import { BOARD_CHANNEL } from './board-link.js';
import { boardHtml, fitFontSize } from './board-render.js';

const q = new URLSearchParams(location.search);
const title = q.get('title') || 'Board';
document.title = title;
const $ = (id) => document.getElementById(id);
$('title').textContent = title;

const num = (key, fallback) => {
  const value = Number(q.get(key));
  return Number.isFinite(value) && q.get(key) !== null ? value : fallback;
};
try {
  window.resizeTo(num('w', 1280), num('h', 748));
  window.moveTo(num('x', 0), num('y', 40));
} catch {
  // a window the page may not move
}

let mermaidReady = false;
function mermaidOn() {
  if (!mermaidReady && window.mermaid) {
    window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'default' });
    mermaidReady = true;
  }
  return mermaidReady;
}

function fit() {
  const sheet = $('sheet');
  const content = $('content');
  const fits = (px) => {
    content.style.fontSize = `${px}px`;
    return sheet.scrollHeight <= sheet.clientHeight + 1;
  };
  content.style.fontSize = `${fitFontSize(fits, { max: 40, min: 15 })}px`;
  document.body.classList.toggle('overflow', sheet.scrollHeight > sheet.clientHeight + 1);
}

async function render(text) {
  const content = $('content');
  content.innerHTML = boardHtml(text, { md: window.marked, purify: window.DOMPurify });
  const empty = !text.trim();
  document.body.classList.toggle('empty', empty);
  // ```mermaid blocks become diagrams
  const blocks = [...content.querySelectorAll('pre > code.language-mermaid')];
  if (blocks.length && mermaidOn()) {
    const nodes = blocks.map((code) => {
      const div = document.createElement('div');
      div.className = 'mermaid';
      div.textContent = code.textContent;
      code.parentElement.replaceWith(div);
      return div;
    });
    try {
      await window.mermaid.run({ nodes });
    } catch (err) {
      console.warn('[board] mermaid:', err);
    }
    // size diagrams in the board's em (mermaid draws its text at 16px), so they grow and shrink with its font
    for (const svg of content.querySelectorAll('.mermaid svg')) {
      const width = svg.viewBox?.baseVal?.width;
      if (!width) continue;
      svg.removeAttribute('height');
      Object.assign(svg.style, { width: '100%', maxWidth: '100%', height: 'auto' });
      Object.assign(svg.parentElement.style, { width: `${width / 16}em`, maxWidth: '100%', margin: '.4em auto' });
    }
  }
  $('updated').textContent = empty
    ? ''
    : new Date().toLocaleTimeString('ja-JP', { hour: '2-digit', minute: '2-digit' });
  fit();
}

window.addEventListener('resize', fit);
// for a helper that drives this window from outside (no bridge page in this browser)
window.animaBoard = { show: (text) => render(String(text ?? '')) };

const channel = new BroadcastChannel(BOARD_CHANNEL);
channel.onmessage = async ({ data } = {}) => {
  if (data?.type !== 'board') return;
  await render(String(data.text ?? ''));
  channel.postMessage({ type: 'board-shown', seq: data.seq });
};
// opened (or reloaded) after the bridge page: ask it for the board
channel.postMessage({ type: 'board-hello' });
