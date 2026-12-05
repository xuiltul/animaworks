"""anima-face — streaming server that makes the meeting page's "face" from the anima's voice
(SoulX-FlashHead Lite; runs in Docker on a GPU machine)

The meeting page (animaworks meeting.html?face=flashhead) connects over WebSocket:
  ws://<host>:<port>/?token=<token>
  On connect the server sends {"type": "hello", "fps": 25, "frames_per_window": 24, "samples_per_window": 15360,
  "sample_rate": 16000, "width": 512, "height": 512, ...}.
  For each "window" (24 frames = 0.96 s) the page sends the voice played during it (16 kHz, int16,
  samples_per_window samples; zeros while silent) as binary: [uint32 window index][int16 × samples_per_window]
  (little-endian).
  The server renders 24 frames per window and returns them as binary: [uint32 window index][uint16 frame count]
  [uint16 render time in ms][uint32 length × frame count][JPEG …]. When it falls behind, old windows are skipped
  without rendering (their audio is still remembered) and answered with a frame count of 0.
  Sending {"type": "reset"} returns the face motion to the source image.
Every new connection resets the face motion and the audio memory. Only one connection at a time (the newest wins).
Exits once nobody has been connected for --idle-exit seconds (to free the GPU after the meeting).

--model selects how the face is made:
  lite (default): SoulX-FlashHead Lite renders the face from the voice for every window (it keeps rendering an
        almost still face even while silent)
  loop: plays an idle loop (blinks, breathing, slight head sway) rendered once from the source image, and redraws
        only the mouth for windows with voice (face_loop.py, LivePortrait + MuseTalk 1.5; silent windows use no GPU)

Start (on the GPU machine):
  docker run -d --rm --name anima-face --device nvidia.com/gpu=0 --ipc=host -p <host-ip>:18520:18520 \
    -v ~/work/SoulX-FlashHead:/fh -v ~/work/anima-face:/af -w /fh --env-file ~/work/anima-face/token.env \
    -e HF_HUB_OFFLINE=1 -e TORCHINDUCTOR_CACHE_DIR=/fh/.cache/inductor -e TRITON_CACHE_DIR=/fh/.cache/triton \
    anima-face:lite python -u /af/face_server.py --image /af/inputs/<anima>.png
  For loop: use the anima-face:loop image with -v ~/work/idle-avatar:/w -w /w/MuseTalk, and pass --model loop
(the anima-meeting controller starts this on join and stops it on leave)
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hmac
import json
import os
import struct
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())  # the FlashHead repo (it reads its config yaml from cwd)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # face_loop.py
from websockets.asyncio.server import serve  # noqa: E402


def log(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, file=sys.stderr, flush=True)


def headroom(src: str, out: str, size: int, scale: float, top: float) -> str:
    """Turn a portrait chest-up picture into a square with background-colored space above the head (FlashHead
    crops the center square, which would otherwise cut off the top of the head)."""
    im = Image.open(src).convert("RGB")
    w = int(size * scale)
    h = int(im.height * w / im.width)
    canvas = Image.new("RGB", (size, size), im.getpixel((8, 8)))
    canvas.paste(im.resize((w, h), Image.LANCZOS), ((size - w) // 2, int(size * top)))
    canvas.save(out)
    return out


class Face:
    """FlashHead streaming (as in generate_video.py's stream: renders the next window from the last 8 s of audio)."""

    def __init__(self, args: argparse.Namespace) -> None:
        from flash_head.inference import (
            get_audio_embedding,
            get_base_data,
            get_infer_params,
            get_pipeline,
            run_pipeline,
        )

        self._embed, self._run = get_audio_embedding, run_pipeline
        image = args.cond
        self.pipeline = get_pipeline(
            world_size=1, ckpt_dir=args.ckpt_dir, model_type=args.model, wav2vec_dir=args.wav2vec_dir
        )
        get_base_data(self.pipeline, cond_image_path_or_dir=image, base_seed=args.seed, use_face_crop=False)
        p = get_infer_params()
        self.motion = p["motion_frames_num"]
        self.frames = p["frame_num"] - self.motion
        self.fps = p["tgt_fps"]
        self.rate = p["sample_rate"]
        self.samples = self.frames * self.rate // self.fps
        self.cached = p["cached_audio_duration"] * self.rate
        self.audio_end = p["cached_audio_duration"] * self.fps
        self.audio_start = self.audio_end - p["frame_num"]
        self.height, self.width = p["height"], p["width"]
        self.quality = args.quality
        self.gpu_jpeg = True
        self.reset()

    def reset(self) -> None:
        self.pipeline.reset_person_name()
        self.audio = collections.deque([0.0] * self.cached, maxlen=self.cached)

    def listen(self, pcm: np.ndarray) -> None:
        self.audio.extend((pcm.astype(np.float32) / 32768.0).tolist())

    def make(self, pcm: np.ndarray, k: int = 0) -> tuple[list[bytes], int]:
        start = time.time()
        self.listen(pcm)
        embedding = self._embed(self.pipeline, np.array(self.audio), self.audio_start, self.audio_end)
        video = self._run(self.pipeline, embedding)[self.motion :]  # frames, height, width, color (0-255)
        frames = video.round().clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2).contiguous()
        return self.encode(frames), int((time.time() - start) * 1000)

    def encode(self, frames: torch.Tensor) -> list[bytes]:
        if self.gpu_jpeg:
            try:
                from torchvision.io import encode_jpeg

                return [bytes(j.cpu().numpy()) for j in encode_jpeg(list(frames), quality=self.quality)]
            except Exception as e:  # noqa: BLE001  builds without GPU JPEG: fall back to CPU
                log("GPU JPEG encoding unavailable, using the CPU:", e)
                self.gpu_jpeg = False
        import cv2

        out = []
        for frame in frames.permute(0, 2, 3, 1).cpu().numpy():
            ok, buf = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            out.append(buf.tobytes())
        return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--fit", choices=["headroom", "none"], default="headroom")
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--top", type=float, default=0.107)
    ap.add_argument("--model", default="lite", help="lite / pro (FlashHead), loop (idle loop + mouth redraw)")
    ap.add_argument("--loop-dir", default="/af/loops", help="loop: idle loop and precomputed data cache (per image)")
    ap.add_argument("--loop-repo", default="/w", help="loop: directory with LivePortrait, MuseTalk and taesd")
    ap.add_argument("--decoder", choices=["taesd", "sd-vae"], default="taesd", help="loop: VAE for the redrawn mouth")
    ap.add_argument("--fade", type=int, default=3, help="loop: frames over which the mouth blends in/out")
    ap.add_argument("--past", type=float, default=2.0, help="loop: seconds of preceding audio used to draw the mouth")
    ap.add_argument("--voice-threshold", type=float, default=0.004, help="loop: voice threshold (RMS per 40 ms)")
    ap.add_argument("--ckpt-dir", default="models/SoulX-FlashHead-1_3B")
    ap.add_argument("--wav2vec-dir", default="models/wav2vec2-base-960h")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quality", type=int, default=82)
    ap.add_argument("--port", type=int, default=18520)
    ap.add_argument("--backlog", type=int, default=2, help="skip rendering old windows when more than this are queued")
    ap.add_argument("--idle-exit", type=float, default=900)
    args = ap.parse_args()
    # FlashHead prints 6 timing lines per window to stdout (20k in a 1-hour meeting): drop them; we log to stderr
    sys.stdout = open(os.devnull, "w")
    token = os.environ.get("ANIMA_FACE_TOKEN", "")
    if len(token) < 16:
        sys.exit("ANIMA_FACE_TOKEN (16+ characters) is not set")

    gpu = ThreadPoolExecutor(max_workers=1)  # always render on the same single thread (for torch.compile)
    loop = asyncio.get_running_loop()
    started = time.time()
    args.cond = (
        headroom(args.image, "/tmp/anima-face-cond.png", 1024, args.scale, args.top)
        if args.fit == "headroom"
        else args.image
    )
    if args.model == "loop":
        from face_loop import LoopFace

        face = await loop.run_in_executor(gpu, LoopFace, args)
        ms = await loop.run_in_executor(gpu, face.warmup)
    else:
        face = await loop.run_in_executor(gpu, Face, args)
        silent = np.zeros(face.samples, dtype=np.int16)
        for _ in range(2):  # the first run takes about 30 s to compile
            _, ms = await loop.run_in_executor(gpu, face.make, silent)
        await loop.run_in_executor(gpu, face.reset)
    log(f"Ready ({time.time() - started:.0f} s, {ms} ms/window, {face.frames} frames/{face.samples / face.rate:.2f} s)")

    hello = json.dumps(
        {
            "type": "hello",
            "fps": face.fps,
            "frames_per_window": face.frames,
            "samples_per_window": face.samples,
            "sample_rate": face.rate,
            "width": face.width,
            "height": face.height,
            "model": args.model,
            "window_ms": ms,
        }
    )
    state = {"current": None, "idle_since": time.time()}

    def process_request(connection, request):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.path).query)
        if not hmac.compare_digest((query.get("token") or [""])[0], token):
            return connection.respond(403, "forbidden\n")
        return None

    async def handler(ws) -> None:
        old = state["current"]
        state["current"] = ws
        if old is not None:
            await old.close(4000, "replaced")
        await loop.run_in_executor(gpu, face.reset)
        peer = ws.remote_address
        log("Connected:", peer)
        await ws.send(hello)
        pending: asyncio.Queue = asyncio.Queue()
        stats = {"made": 0, "skipped": 0, "ms": 0, "bytes": 0, "drawn": 0, "drawn_ms": 0}

        def pack(index: int, jpegs: list[bytes], ms: int) -> bytes:
            message = struct.pack("<IHH", index, len(jpegs), min(ms, 65535))
            return message + b"".join(struct.pack("<I", len(j)) for j in jpegs) + b"".join(jpegs)

        async def work() -> None:
            while True:
                index, pcm = await pending.get()
                if pcm is None:
                    await loop.run_in_executor(gpu, face.reset)
                    continue
                if pending.qsize() >= args.backlog:  # falling behind: remember this window's audio and skip it
                    stats["skipped"] += 1
                    if hasattr(face, "fallback"):  # loop: return the loop frames without redrawing
                        await ws.send(pack(index, await loop.run_in_executor(gpu, face.fallback, pcm, index), 0))
                    else:
                        await loop.run_in_executor(gpu, face.listen, pcm)
                        await ws.send(struct.pack("<IHH", index, 0, 0))
                    continue
                jpegs, ms = await loop.run_in_executor(gpu, face.make, pcm, index)
                message = pack(index, jpegs, ms)
                await ws.send(message)
                stats["made"] += 1
                stats["ms"] += ms
                stats["bytes"] += len(message)
                if ms:
                    stats["drawn"] += 1
                    stats["drawn_ms"] += ms
                if stats["made"] % 60 == 0:
                    drawn = (
                        f", mouth drawn in {stats['drawn']} windows (avg {stats['drawn_ms'] // stats['drawn']} ms)"
                        if args.model == "loop" and stats["drawn"]
                        else ""
                    )
                    log(
                        f"{stats['made']} windows, avg {stats['ms'] // stats['made']} ms, "
                        f"{stats['bytes'] // stats['made'] // 1024} KB/window, skipped {stats['skipped']}{drawn}"
                    )

        worker = asyncio.create_task(work())
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    if len(message) != 4 + 2 * face.samples:
                        continue
                    index = struct.unpack_from("<I", message)[0]
                    pending.put_nowait((index, np.frombuffer(message, dtype="<i2", offset=4).copy()))
                else:
                    try:
                        if json.loads(message).get("type") == "reset":
                            pending.put_nowait((0, None))
                    except ValueError:
                        pass
        finally:
            worker.cancel()
            if state["current"] is ws:
                state["current"] = None
                state["idle_since"] = time.time()
            log("Disconnected:", peer, stats)

    async def watch_idle() -> None:
        while True:
            await asyncio.sleep(15)
            if state["current"] is None and time.time() - state["idle_since"] > args.idle_exit:
                log(f"{args.idle_exit:.0f} s without a connection, exiting")
                os._exit(0)

    asyncio.create_task(watch_idle())
    async with serve(
        handler,
        "0.0.0.0",
        args.port,
        process_request=process_request,
        compression=None,
        max_size=1 << 20,
        ping_interval=20,
        ping_timeout=20,
    ):
        log(f"Listening (:{args.port})")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
