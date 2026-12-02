#!/bin/bash
# $1 = expression dir (src.png = the realistic bust-up). Then run align_frames.py on it.
cd "$1" || exit 1
timeout 900 grok --always-approve -p "You are doing image editing only. The file ./src.png is a photorealistic portrait photo (bust-up) of a fictional young woman. Using the image_edit tool with src.png as the source, create exactly 3 edited variants in the current directory. CRITICAL: each variant must be IDENTICAL to the source in every way (same person and face, pose, hair, clothes, colors, lighting, background, composition, framing, photographic style, and the source's facial expression) except the single described change. Keep it a real photograph, not an illustration.
1. eyes_closed.png — both eyes gently closed (natural relaxed blink, eyelids down). Mouth unchanged from source.
2. mouth_half.png — lips slightly parted as if speaking softly. Eyes unchanged from source.
3. mouth_open.png — mouth clearly open as if speaking a vowel (natural, not shouting). Eyes unchanged from source.
Save each output as PNG with those exact filenames. After creating all 3, run 'ls -la *.png' and stop."
