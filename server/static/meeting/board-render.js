// AnimaWorks - Digital Anima Framework
// Copyright (C) 2026 AnimaWorks Authors
// SPDX-License-Identifier: Apache-2.0
//
// Drawing the meeting board (meeting-board.html): Markdown to safe HTML, and the
// font size at which it fits the shared window.

import { escapeHtml } from '../shared/html-utils.js';

// Markdown → HTML that is safe to insert. `md` is marked and `purify` DOMPurify
// (both loaded from the CDN); without them the text is shown as it is.
export function boardHtml(text, { md, purify } = {}) {
  const source = String(text ?? '');
  if (!source.trim()) return '';
  if (typeof md?.parse !== 'function' || typeof purify?.sanitize !== 'function') {
    return `<pre class="plain">${escapeHtml(source)}</pre>`;
  }
  return purify.sanitize(md.parse(source, { gfm: true, breaks: true }));
}

// The largest font size (px, in half pixels) between min and max at which the
// board fits: fits(size) sets the size and says whether everything is visible.
export function fitFontSize(fits, { max = 40, min = 14 } = {}) {
  if (fits(max)) return max;
  if (!fits(min)) return min;
  let lo = min;
  let hi = max;
  while (hi - lo > 0.5) {
    const mid = (lo + hi) / 2;
    if (fits(mid)) lo = mid;
    else hi = mid;
  }
  return Math.floor(lo * 2) / 2;
}
