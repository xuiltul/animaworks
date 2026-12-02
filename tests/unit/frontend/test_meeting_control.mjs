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
