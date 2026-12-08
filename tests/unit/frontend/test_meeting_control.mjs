// meeting-control: the bridge asks the meeting client to unmute before speaking.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { createMeetingControl } = await import('../../../server/static/meeting/meeting-control.js');

function fakeClient(responses) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, method: init.method, token: init.headers['X-Anima-Meeting-Token'] });
    const next = responses.shift() ?? { status: 200, body: {} };
    if (next.throws) throw new Error(next.throws);
    return { ok: next.status === 200, status: next.status, json: async () => next.body };
  };
  return { calls, fetchImpl };
}

test('without a control endpoint nothing is called', async () => {
  const control = createMeetingControl({ fetchImpl: () => assert.fail('no call expected') });
  assert.equal(control.enabled, false);
  assert.equal(await control.ensureUnmuted(), null);
  assert.equal(await control.waitForMeeting(), true);
});

test('unmute sends the token, and calls close together share one request', async () => {
  let t = 1000;
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { meeting: true, muted: false, changed: true } },
    { status: 200, body: { meeting: true, muted: false, changed: false } },
  ]);
  const control = createMeetingControl({ url: 'http://127.0.0.1:18510/', token: 'tk', fetchImpl, now: () => t });
  const [a, b] = await Promise.all([control.ensureUnmuted(), control.ensureUnmuted()]);
  assert.equal(a, b);
  assert.deepEqual(calls, [{ url: 'http://127.0.0.1:18510/unmute', method: 'POST', token: 'tk' }]);
  t += 1000;
  assert.equal(await control.ensureUnmuted(), null); // within 3 s of the last one
  t += 3000;
  await control.ensureUnmuted();
  assert.equal(calls.length, 2);
});

test('waitForMeeting polls until the client is in the meeting', async () => {
  let t = 0;
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { meeting: false } },
    { status: 200, body: { meeting: false } },
    { status: 200, body: { meeting: true, muted: true } },
  ]);
  const waits = [];
  const control = createMeetingControl({
    url: 'http://c', token: 'tk', fetchImpl, now: () => t, sleep: async (ms) => { t += ms; },
  });
  assert.equal(await control.waitForMeeting({ onWait: (s) => waits.push(s.meeting) }), true);
  assert.equal(calls.length, 3);
  assert.deepEqual(waits, [false, false]);
});

test('waitForMeeting gives up at once when the control cannot tell, and after the timeout', async () => {
  const denied = createMeetingControl({
    url: 'http://c', fetchImpl: fakeClient([{ status: 503, body: { error: 'Accessibility' } }]).fetchImpl,
  });
  assert.equal(await denied.waitForMeeting(), false);
  const down = createMeetingControl({ url: 'http://c', fetchImpl: fakeClient([{ throws: 'refused' }]).fetchImpl });
  assert.equal(await down.waitForMeeting(), false);

  let t = 0;
  const never = createMeetingControl({
    url: 'http://c',
    fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ meeting: false }) }),
    now: () => t,
    sleep: async (ms) => { t += ms; },
  });
  assert.equal(await never.waitForMeeting({ timeoutMs: 10000, intervalMs: 2000 }), false);
});

test('screen returns the picture, or an error without one', async () => {
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { media_type: 'image/jpeg', data: 'QUJD', width: 10, height: 8 } },
    { status: 503, body: { error: 'Screen Recording is not granted' } },
  ]);
  const control = createMeetingControl({ url: 'http://c/', token: 'tk', fetchImpl });
  assert.deepEqual(await control.screen(), { media_type: 'image/jpeg', data: 'QUJD' });
  assert.deepEqual(calls[0], { url: 'http://c/screen', method: 'GET', token: 'tk' });
  assert.deepEqual(await control.screen(), { error: 'Screen Recording is not granted' });
  assert.deepEqual(await createMeetingControl({}).screen(), { error: 'no meeting control' });
});

test('participants returns the list, or null when it cannot be read', async () => {
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { participants: [{ name: '渡邉 栄彦ZP', muted: false }] } },
    { status: 409, body: { error: 'not in a meeting', participants: [] } },
  ]);
  const control = createMeetingControl({ url: 'http://c', token: 'tk', fetchImpl });
  assert.deepEqual(await control.participants(), [{ name: '渡邉 栄彦ZP', muted: false }]);
  assert.deepEqual(calls[0], { url: 'http://c/participants', method: 'GET', token: 'tk' });
  assert.equal(await control.participants(), null);
  assert.equal(await createMeetingControl({}).participants(), null);
});

test('chat posts the text, and says why when it could not', async () => {
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { posted: true } },
    { status: 409, body: { posted: false, error: 'no chat in this meeting' } },
  ]);
  const control = createMeetingControl({ url: 'http://c', token: 'tk', fetchImpl });
  assert.deepEqual(await control.chat('Issue #9400 & 確認'), { posted: true });
  assert.deepEqual(calls[0], {
    url: `http://c/chat?text=${encodeURIComponent('Issue #9400 & 確認')}`, method: 'POST', token: 'tk',
  });
  assert.deepEqual(await control.chat('x'), { posted: false, error: 'no chat in this meeting' });
  assert.deepEqual(await createMeetingControl({}).chat('x'), { posted: false, error: 'no meeting control' });
});

test('share names the board window, and stopShare ends the share; both say why when they could not', async () => {
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { shared: true } },
    { status: 409, body: { shared: false, error: 'Host disabled participant screen sharing.' } },
    { status: 200, body: { stopped: true } },
    { status: 404, body: { error: 'not found' } },
  ]);
  const control = createMeetingControl({ url: 'http://c', token: 'tk', fetchImpl });
  assert.deepEqual(await control.share('さくらのボード'), { shared: true });
  assert.deepEqual(calls[0], {
    url: `http://c/share?title=${encodeURIComponent('さくらのボード')}`, method: 'POST', token: 'tk',
  });
  assert.deepEqual(await control.share('さくらのボード'), {
    shared: false, error: 'Host disabled participant screen sharing.',
  });
  assert.deepEqual(await control.stopShare(), { stopped: true });
  assert.deepEqual(calls[2], { url: 'http://c/share-stop', method: 'POST', token: 'tk' });
  // a body without screen sharing (an older helper) answers 404
  assert.deepEqual(await control.stopShare(), { stopped: false, error: 'not found' });
  assert.deepEqual(await createMeetingControl({}).share('x'), { shared: false, error: 'no meeting control' });
});

test('leave quits the meeting client, and counts a client that is not running as left', async () => {
  const { calls, fetchImpl } = fakeClient([
    { status: 200, body: { left: true } },
    { status: 200, body: { left: false, zoom: false } },
    { status: 503, body: { error: 'Accessibility' } },
  ]);
  const control = createMeetingControl({ url: 'http://c', token: 'tk', fetchImpl });
  assert.deepEqual(await control.leave(), { left: true });
  assert.deepEqual(calls[0], { url: 'http://c/leave', method: 'POST', token: 'tk' });
  assert.deepEqual(await control.leave(), { left: true });
  assert.deepEqual(await control.leave(), { left: false, error: 'Accessibility' });
  assert.deepEqual(await createMeetingControl({}).leave(), { left: false, error: 'no meeting control' });
});

test('board sends the Markdown as the request body and says whether the helper showed it', async () => {
  const calls = [];
  const answers = [{ status: 200, body: { shown: true } }, { status: 409, body: { shown: false, error: 'no board window' } }];
  const fetchImpl = async (url, init) => {
    calls.push({ url, method: init.method, body: init.body });
    const next = answers.shift();
    return { ok: next.status === 200, status: next.status, json: async () => next.body };
  };
  const control = createMeetingControl({ url: 'http://c', token: 'tk', fetchImpl });
  assert.equal(await control.board('# 議題\n- 予算'), true);
  assert.deepEqual(calls[0], { url: 'http://c/board', method: 'POST', body: '# 議題\n- 予算' });
  assert.equal(await control.board(''), false);
  assert.equal(calls[1].body, '');
  assert.equal(await createMeetingControl({}).board('x'), false);
});
