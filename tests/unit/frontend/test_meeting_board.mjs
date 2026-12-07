// The meeting board: the bridge page passes the Anima's Markdown to the board window,
// which draws it safely and as large as fits.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { createBoardLink, BOARD_CHANNEL } = await import('../../../server/static/meeting/board-link.js');
const { boardHtml, fitFontSize } = await import('../../../server/static/meeting/board-render.js');

// Two ends of one channel: what one posts, the other receives.
function channelPair() {
  const a = { sent: [], onmessage: null };
  const b = { sent: [], onmessage: null };
  a.postMessage = (data) => { a.sent.push(data); queueMicrotask(() => b.onmessage?.({ data })); };
  b.postMessage = (data) => { b.sent.push(data); queueMicrotask(() => a.onmessage?.({ data })); };
  return [a, b];
}

function manualTimers() {
  const pending = [];
  return { setTimer: (fn) => pending.push(fn), fire: () => pending.splice(0).forEach((fn) => fn()) };
}

test('the board window acknowledges what it showed', async () => {
  const [bridge, board] = channelPair();
  const shown = [];
  board.onmessage = ({ data }) => {
    shown.push(data.text);
    board.postMessage({ type: 'board-shown', seq: data.seq });
  };
  const link = createBoardLink({ channel: bridge, setTimer: () => {} });
  assert.equal(await link.show('# 議題'), true);
  assert.equal(await link.show(''), true);
  assert.deepEqual(shown, ['# 議題', '']);
  assert.equal(link.text, '');
});

test('without a board window, show gives up after the timeout', async () => {
  const [bridge] = channelPair();
  const timers = manualTimers();
  const link = createBoardLink({ channel: bridge, setTimer: timers.setTimer });
  const result = link.show('x');
  timers.fire();
  assert.equal(await result, false);
});

test('an acknowledgement of an older write does not answer a newer one', async () => {
  const [bridge, board] = channelPair();
  const timers = manualTimers();
  const link = createBoardLink({ channel: bridge, setTimer: timers.setTimer });
  const first = link.show('a');
  const second = link.show('b');
  board.postMessage({ type: 'board-shown', seq: 2 });
  assert.equal(await second, true);
  timers.fire();
  assert.equal(await first, false);
});

test('a board window that opens later is sent the current board', async () => {
  const [bridge, board] = channelPair();
  const link = createBoardLink({ channel: bridge, setTimer: () => {} });
  const pending = link.show('# いまの板');
  board.postMessage({ type: 'board-hello' });
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(bridge.sent.at(-1), { type: 'board', text: '# いまの板', seq: 0 });
  board.postMessage({ type: 'board-shown', seq: 1 });
  assert.equal(await pending, true);
  assert.equal(BOARD_CHANNEL, 'animaworks-meeting-board');
});

test('Markdown goes through the sanitizer; without the libraries the text is shown escaped', () => {
  const calls = [];
  const md = { parse: (src, opts) => { calls.push(opts); return `<p>${src}</p>`; } };
  const purify = { sanitize: (html) => html.replace(/<script.*?<\/script>/g, '') };
  assert.equal(boardHtml('a<script>x</script>', { md, purify }), '<p>a</p>');
  assert.deepEqual(calls, [{ gfm: true, breaks: true }]);
  assert.equal(boardHtml('<b>&', {}), '<pre class="plain">&lt;b&gt;&amp;</pre>');
  assert.equal(boardHtml('  \n', { md, purify }), '');
  assert.equal(boardHtml('x', { md }), '<pre class="plain">x</pre>'); // never unsanitized
});

test('the font is the largest size that fits', () => {
  assert.equal(fitFontSize(() => true, { max: 40, min: 14 }), 40);
  assert.equal(fitFontSize(() => false, { max: 40, min: 14 }), 14);
  assert.equal(fitFontSize((px) => px <= 23.4, { max: 40, min: 14 }), 23);
  assert.equal(fitFontSize((px) => px <= 30.7, { max: 40, min: 14 }), 30.5);
});
