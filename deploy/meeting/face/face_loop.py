"""The "idle loop" face for anima-face (face_server.py --model loop).

Once per source image, a 12-second loop with blinks, breathing and slight head sway is rendered with LivePortrait.
Silent windows return the loop frames as they are (no GPU). Only for windows with voice, the lower half of the face
in the loop frames is redrawn with MuseTalk 1.5 and blended in (over 3 frames when the voice starts or stops).
Windows are 24 frames = 0.96 s as in face_server, and window k shows loop frames (k * 24 + j) (consecutive window
indices continue the loop).

The loop and its precomputed data (face box, latents, blend masks) are stored per source image under
--loop-dir/<fingerprint of the image and the recipe>/ and reused.
License warning: building the loop and finding the face box use LivePortrait's face detection (InsightFace det_10g
and 2d106det). The InsightFace models are for non-commercial research use only; replace them (e.g. with MediaPipe)
before using or distributing this commercially.

Container (image anima-face:loop): /w holds LivePortrait, MuseTalk (models/) and taesd; the working directory is
/w/MuseTalk.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

LOOP_VERSION = 1  # bump when the loop recipe changes (new fingerprint, so loops are rebuilt)
FPS, WIN, RATE = 25, 24, 16000


def log(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, file=sys.stderr, flush=True)


def make_loop(
    repo: str,
    image: str,
    out: str,
    seconds: float = 12.0,
    size: int = 512,
    blinks: tuple[float, ...] = (1.7, 5.2, 5.55, 8.4, 11.0),
) -> None:
    """Render an idle loop (size×size, 25 fps, `seconds` long, RGB) from the square source image into out (.npy).
    Every motion is periodic in `seconds`, so the first frame follows the last one seamlessly. Mouth and expression
    stay as in the source image."""
    sys.path.insert(0, f"{repo}/LivePortrait")
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper
    from src.utils.camera import get_rotation_matrix
    from src.utils.crop import paste_back, prepare_paste_back
    from src.utils.cropper import Cropper
    from src.utils.retargeting_utils import calc_eye_close_ratio

    cwd = os.getcwd()
    os.chdir(f"{repo}/LivePortrait")  # it loads weights from relative paths
    try:
        inf, crop_cfg = InferenceConfig(), CropConfig()
        inf.flag_use_half_precision = True
        wrapper = LivePortraitWrapper(inference_cfg=inf)
        cropper = Cropper(crop_cfg=crop_cfg, flag_force_cpu=True)  # CPU detection, once (onnxruntime CUDA mismatch)
    finally:
        os.chdir(cwd)
    img = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    crop = cropper.crop_source_image(img, crop_cfg)
    if crop is None:
        raise RuntimeError("no face found in the source image")
    I_s = wrapper.prepare_source(crop["img_crop_256x256"])
    s = wrapper.get_kp_info(I_s)
    f_s = wrapper.extract_feature_3d(I_s)
    x_s = wrapper.transform_keypoint(s)
    lmk = crop["lmk_crop"]
    mask = prepare_paste_back(inf.mask_crop, crop["M_c2o"], dsize=(W, H))
    p0, y0, r0 = (float(s[k]) for k in ("pitch", "yaw", "roll"))

    N = int(round(seconds * FPS))
    L = N / FPS
    t = np.arange(N) / FPS
    rng = np.random.default_rng(3)

    def periodic(amp: float, harmonics: list[tuple[int, float]]) -> np.ndarray:
        """Smooth sway with period L (sum of a few harmonics with random phases)"""
        v = np.zeros(N)
        for h, w in harmonics:
            v += w * np.sin(2 * math.pi * h * t / L + rng.uniform(0, 2 * math.pi))
        return amp * v / sum(w for _, w in harmonics)

    breath = np.sin(2 * math.pi * round(L / 4.0) * t / L)  # about once every 4 s (a whole number of times per period L)
    pitch = p0 + 0.6 * breath + periodic(1.2, [(1, 1.0), (2, 0.5), (3, 0.3)])
    yaw = y0 + periodic(2.0, [(1, 1.0), (2, 0.6), (5, 0.15)])
    roll = r0 + periodic(1.2, [(1, 1.0), (3, 0.4)])
    ty = 0.004 * breath  # rises slightly on the in-breath
    scale = 1 + 0.004 * breath
    shape = [0.55, 0.15, 0.0, 0.08, 0.35, 0.7, 0.92]  # blink: close in 3 frames, open in 4 (× source eye opening)
    eye = np.ones(N)
    for b in blinks:
        k0 = int(round(b * FPS))
        for j, v in enumerate(shape):
            eye[(k0 + j) % N] = min(eye[(k0 + j) % N], v)

    c_s_eye = float(calc_eye_close_ratio(lmk[None]).mean())
    x_c, exp, sc, tt = s["kp"], s["exp"], s["scale"], s["t"]

    def deg(v: float) -> torch.Tensor:
        return torch.tensor([[float(v)]], dtype=torch.float32, device=x_c.device)

    frames = np.empty((N, size, size, 3), np.uint8)
    for i in range(N):
        R = get_rotation_matrix(deg(pitch[i]), deg(yaw[i]), deg(roll[i]))
        t_new = tt.clone()
        t_new[..., 1] += float(ty[i])
        x_d = sc * float(scale[i]) * (x_c.view(1, -1, 3) @ R + exp.view(1, -1, 3))
        x_d[:, :, 0:2] += t_new[:, None, 0:2]
        # open-eye frames take the same path too (no jump around blinks)
        x_d = x_d + wrapper.retarget_eye(x_s, wrapper.calc_combined_eye_ratio([[c_s_eye * eye[i]]], lmk))
        x_d = wrapper.stitching(x_s, x_d)
        I_p = wrapper.parse_output(wrapper.warp_decode(f_s, x_s, x_d)["out"])[0]
        frames[i] = cv2.resize(paste_back(I_p, crop["M_c2o"], img, mask), (size, size), interpolation=cv2.INTER_AREA)
    np.save(out, frames)
    del wrapper, cropper
    torch.cuda.empty_cache()


class LoopFace:
    """Same interface as face_server's Face: make(pcm, index) → (JPEGs, ms), listen, reset, fallback, warmup."""

    def __init__(self, args) -> None:
        torch.set_grad_enabled(False)
        repo = args.loop_repo
        sys.path.insert(0, f"{repo}/MuseTalk")
        sys.path.insert(0, f"{repo}/LivePortrait")
        os.chdir(f"{repo}/MuseTalk")  # MuseTalk reads ./models/…
        self.dev = torch.device("cuda")
        self.fps, self.frames, self.rate = FPS, WIN, RATE
        self.samples = WIN * RATE // FPS
        self.quality = args.quality
        self.fade = args.fade
        self.threshold = args.voice_threshold * 32768

        with open(args.cond, "rb") as f:
            key = hashlib.sha256(f.read() + f"loop-v{LOOP_VERSION}".encode()).hexdigest()[:16]
        d = os.path.join(args.loop_dir, key)
        os.makedirs(d, exist_ok=True)
        frames_path = os.path.join(d, "idle_frames.npy")
        if not os.path.isfile(frames_path):
            log("Building the idle loop (first time for this image, about 1 minute)")
            t = time.time()
            make_loop(repo, args.cond, frames_path + ".tmp.npy")
            os.replace(frames_path + ".tmp.npy", frames_path)
            log(f"Built the idle loop ({time.time() - t:.0f} s)")
        idle = np.load(frames_path)
        self.idle = np.ascontiguousarray(idle[..., ::-1])  # BGR (MuseTalk's channel order)
        self.N, self.height, self.width = idle.shape[:3]

        from diffusers import AutoencoderTiny
        from transformers import AutoFeatureExtractor, WhisperModel

        from musetalk.utils.utils import load_all_model  # isort: skip  (keep after transformers, as tested)

        vae, unet, pe = load_all_model(
            unet_model_path="./models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="./models/musetalkV15/musetalk.json",
            device=self.dev,
        )
        self.pe = pe.half().to(self.dev)
        self.unet = unet.model.half().to(self.dev)
        vae.vae = vae.vae.half().to(self.dev)
        self.ts = torch.tensor([0], device=self.dev)
        self.fe = AutoFeatureExtractor.from_pretrained("./models/whisper")
        self.whisper = WhisperModel.from_pretrained("./models/whisper").to(self.dev, torch.float16).eval()
        self.prepare(d, vae)
        self.sd_vae = vae if args.decoder == "sd-vae" else None
        self.taesd = None
        if args.decoder == "taesd":
            self.taesd = AutoencoderTiny.from_pretrained(f"{repo}/taesd", torch_dtype=torch.float16).to(self.dev)
            del vae
            torch.cuda.empty_cache()
        self.idle_jpegs = self.encode(list(self.idle))
        self.history = int(args.past * RATE) + self.samples
        self.reset()

    def prepare(self, d: str, vae) -> None:
        """Precompute the face box, the latents of every loop frame and the blend masks. Kept in d and reused."""
        meta_path, lat_path, mask_path = (os.path.join(d, n) for n in ("prep.json", "latents.pt", "masks.npy"))
        if os.path.isfile(meta_path) and os.path.isfile(lat_path) and os.path.isfile(mask_path):
            meta = json.load(open(meta_path))
            self.bbox, self.crop_box = meta["bbox"], meta["crop_box"]
            self.latents = torch.load(lat_path, weights_only=True).to(self.dev)
            self.masks = np.load(mask_path)
            return
        log("Preparing the idle loop (first time for this image, about 30 seconds)")
        from src.utils.face_analysis_diy import FaceAnalysisDIY  # isort: skip  (LivePortrait first, as tested)

        from musetalk.utils.blending import get_image_prepare_material  # isort: skip
        from musetalk.utils.face_parsing import FaceParsing  # isort: skip

        fa = FaceAnalysisDIY(
            name="buffalo_l",
            root=f"{os.path.dirname(os.getcwd())}/LivePortrait/pretrained_weights/insightface",
            providers=["CPUExecutionProvider"],
        )
        fa.prepare(ctx_id=-1, det_size=(512, 512))
        boxes = []
        for i in range(0, self.N, 10):
            faces = fa.get(self.idle[i], flag_do_landmark_2d_106=True)
            if faces:
                boxes.append(faces[0].bbox)
        if not boxes:
            raise RuntimeError("no face found in the idle loop")
        # head motion in the loop is only a few px, so use one box (per-frame detection makes the box jitter)
        x1, y1, x2, y2 = np.median(np.array(boxes), axis=0).round().astype(int).tolist()
        y2 = min(y2 + 10, self.height)  # MuseTalk 1.5 chin margin (extra_margin)
        self.bbox = [x1, y1, x2, y2]
        fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        latents, masks, crop_box = [], [], None
        for f in self.idle:
            crop = cv2.resize(f[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents.append(vae.get_latents_for_unet(crop))
            m, crop_box = get_image_prepare_material(f, self.bbox, fp=fp, mode="jaw")
            masks.append(m if m.ndim == 2 else m[..., 0])
        self.crop_box = [int(v) for v in crop_box]
        xs, ys, xe, ye = self.crop_box
        if xs < 0 or ys < 0 or xe > self.width or ye > self.height:
            raise RuntimeError(f"face blend region extends beyond the image: {self.crop_box}")
        self.latents = torch.cat(latents, 0).to(self.dev, torch.float16)
        self.masks = np.stack(masks)
        torch.save(self.latents.cpu(), lat_path)
        np.save(mask_path, self.masks)
        json.dump({"bbox": self.bbox, "crop_box": self.crop_box}, open(meta_path, "w"))
        del fp, fa
        torch.cuda.empty_cache()

    def reset(self) -> None:
        self.audio = collections.deque([0.0] * self.history, maxlen=self.history)
        self.prev_voiced = False

    def voiced(self, pcm: np.ndarray) -> bool:
        """A window is "voiced" if the level of any 40 ms chunk exceeds the threshold"""
        x = pcm.astype(np.float32)
        n = len(x) // 640 * 640
        return bool(n and np.sqrt((x[:n].reshape(-1, 640) ** 2).mean(1)).max() > self.threshold)

    def index(self, k: int) -> list[int]:
        return [(k * WIN + j) % self.N for j in range(WIN)]

    def listen(self, pcm: np.ndarray, k: int = 0) -> None:
        self.audio.extend((pcm.astype(np.float32) / 32768.0).tolist())
        self.prev_voiced = self.voiced(pcm)

    def fallback(self, pcm: np.ndarray, k: int) -> list[bytes]:
        """When falling behind: remember the audio and return only the loop frames (no GPU)"""
        self.listen(pcm, k)
        return [self.idle_jpegs[i] for i in self.index(k)]

    def whisper_frames(self) -> torch.Tensor:
        """Audio features for the last 24 frames of the remembered audio (the last `past` seconds + this window),
        sliced the way MuseTalk does (zero-padded beyond the end)"""
        buf = np.array(self.audio, dtype=np.float32)
        feat = self.fe(buf, sampling_rate=RATE, return_tensors="pt").input_features.to(self.dev, torch.float16)
        hs = torch.stack(self.whisper.encoder(feat, output_hidden_states=True).hidden_states, dim=2)
        hs = hs[:, : math.floor(len(buf) / RATE * 50)]
        hs = torch.cat([torch.zeros_like(hs[:, :4]), hs, torch.zeros_like(hs[:, :12])], 1)
        nf = math.floor(len(buf) / RATE * FPS)
        return torch.cat([hs[:, 2 * i : 2 * i + 10] for i in range(nf - WIN, nf)], 0).reshape(WIN, 50, 384)

    def draw(self, latents: torch.Tensor, w: torch.Tensor) -> np.ndarray:
        """256×256 face (BGR) with the mouth area redrawn"""
        pred = self.unet(latents, self.ts, encoder_hidden_states=self.pe(w)).sample
        if self.taesd is not None:
            x = (self.taesd.decode(pred).sample / 2 + 0.5).clamp(0, 1)
            return (x.permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]
        return np.concatenate([self.sd_vae.decode_latents(pred[i : i + 8]) for i in range(0, len(pred), 8)])

    def blend(self, i: int, face: np.ndarray, alpha: float) -> np.ndarray:
        """Blend the redrawn face into loop frame i (same as MuseTalk's get_image_blending, in numpy)"""
        x1, y1, x2, y2 = self.bbox
        xs, ys, xe, ye = self.crop_box
        out = self.idle[i].copy()
        region = out[ys:ye, xs:xe].astype(np.float32)
        big = region.copy()
        big[y1 - ys : y2 - ys, x1 - xs : x2 - xs] = cv2.resize(face, (x2 - x1, y2 - y1))
        m = self.masks[i][..., None].astype(np.float32) * (alpha / 255.0)
        out[ys:ye, xs:xe] = (big * m + region * (1 - m)).round().astype(np.uint8)
        return out

    def encode(self, frames: list[np.ndarray]) -> list[bytes]:
        from torchvision.io import encode_jpeg

        out = []
        for i in range(0, len(frames), 50):
            batch = [
                torch.from_numpy(np.ascontiguousarray(f[..., ::-1])).permute(2, 0, 1).to(self.dev)
                for f in frames[i : i + 50]
            ]
            out += [bytes(j.cpu().numpy()) for j in encode_jpeg(batch, quality=self.quality)]
        return out

    def make(self, pcm: np.ndarray, k: int = 0) -> tuple[list[bytes], int]:
        start = time.time()
        self.audio.extend((pcm.astype(np.float32) / 32768.0).tolist())
        voiced = self.voiced(pcm)
        idx = self.index(k)
        if not voiced and not self.prev_voiced:
            return [self.idle_jpegs[i] for i in idx], 0
        # Voiced window: redraw all 24 frames (after silence, blend in from the original mouth over the first `fade`)
        # Window right after the voice ends: redraw only the first `fade` frames, fading back to the original mouth
        n = WIN if voiced else self.fade
        rec = self.draw(self.latents[idx[:n]], self.whisper_frames()[:n])
        drawn = []
        for j in range(n):
            if not voiced:
                alpha = 1 - (j + 1) / (self.fade + 1)
            elif not self.prev_voiced and j < self.fade:
                alpha = (j + 1) / (self.fade + 1)
            else:
                alpha = 1.0
            drawn.append(self.blend(idx[j], rec[j], alpha))
        jpegs = self.encode(drawn) + [self.idle_jpegs[i] for i in idx[n:]]
        self.prev_voiced = voiced
        return jpegs, max(1, int((time.time() - start) * 1000))

    def warmup(self) -> int:
        noise = (np.random.default_rng(0).standard_normal(self.samples) * 3000).astype(np.int16)
        ms = 0
        for k in range(3):
            _, ms = self.make(noise, k)
        self.reset()
        return ms
