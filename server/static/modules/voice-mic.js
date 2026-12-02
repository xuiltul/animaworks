const AUDIO_CONSTRAINTS = {
  sampleRate: 48000,
  channelCount: 1,
  noiseSuppression: true,
  autoGainControl: true,
};

function isEchoAllUnsupported(err) {
  return (
    (err?.name === 'OverconstrainedError' &&
      (!err.constraint || err.constraint === 'echoCancellation')) ||
    (err?.name === 'TypeError' && /echoCancellation|constraint/i.test(err?.message || ''))
  );
}

// Meeting bridge: capture a specific input (e.g. a virtual audio cable) as-is.
let _inputOverride = null;

/**
 * Use a fixed input device without voice processing (or `null` to restore).
 * @param {{deviceId?: string} | null} override
 */
export function setVoiceInputOverride(override) {
  _inputOverride = override || null;
}

export async function acquireVoiceStream() {
  if (_inputOverride) {
    const audio = {
      sampleRate: 48000,
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    };
    if (_inputOverride.deviceId) audio.deviceId = { exact: _inputOverride.deviceId };
    const stream = await navigator.mediaDevices.getUserMedia({ audio });
    return { stream, aecAll: false };
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { ...AUDIO_CONSTRAINTS, echoCancellation: { exact: 'all' } },
    });
  } catch (err) {
    if (!isEchoAllUnsupported(err)) throw err;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { ...AUDIO_CONSTRAINTS, echoCancellation: true },
    });
    return { stream, aecAll: false };
  }

  if (stream.getAudioTracks()[0]?.getSettings?.().echoCancellation === 'all') {
    return { stream, aecAll: true };
  }

  stream.getTracks().forEach((track) => track.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { ...AUDIO_CONSTRAINTS, echoCancellation: true },
  });
  return { stream, aecAll: false };
}
