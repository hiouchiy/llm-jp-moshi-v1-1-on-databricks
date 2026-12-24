"""Shared code for the AI Runtime run and the Model Serving PyFunc (LLM-jp-Moshi-v1.1-base).

Offline full-duplex inference: a user's speech clip (any sample rate, mono) is followed by a few seconds of
silence and streamed into Moshi frame by frame (80 ms per frame, 12.5 Hz), exactly as a live session would do.
At every frame Moshi emits one text token (its "inner monologue") and eight Mimi audio codes, so it can speak
while it listens. We collect the generated audio (24 kHz) and the text stream.

Test audio: FLEURS test split (google/fleurs, CC-BY-4.0), ja_jp (plus one en_us clip), first N unique
utterances in test.tsv order, pinned to a dataset revision.
"""
import io
import json
import os
import tarfile
import threading
import time
import unicodedata
import wave
from contextlib import ExitStack

import numpy as np

MODEL_ID = "llm-jp/llm-jp-moshi-v1.1-base"
MODEL_REVISION = "6a1dccb7f91bb882a97b0aa36ded9dbeaa2008be"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer_spm_32k_3.model",
               "tokenizer-e351c8d8-checkpoint125.safetensors", "LICENSE"]
FLEURS = {"repo": "google/fleurs", "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd"}
LANG_DIRS = {"ja": "ja_jp", "en": "en_us"}
MOSHI_SR = 24000
FRAME_RATE = 12.5
DEFAULT_PAD_SEC = 4.0      # silence appended after the user's clip, so Moshi has room to answer
_JA = None


def now_jst():
    return time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))


def log(*a):
    print(*a, flush=True)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1)


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 4)


def has_japanese(s):
    return any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in s or "")


# ---------------------------------------------------------------- audio I/O (numpy + soundfile/scipy)
def read_audio(raw_or_path):
    """bytes or path -> (float32 mono, sample_rate)"""
    import soundfile as sf
    src = io.BytesIO(raw_or_path) if isinstance(raw_or_path, (bytes, bytearray)) else raw_or_path
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), int(sr)


def to_24k(x, sr):
    if sr == MOSHI_SR:
        return x.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(MOSHI_SR, sr)
    return resample_poly(x, MOSHI_SR // g, sr // g).astype(np.float32)


def wav_bytes(x, sr=MOSHI_SR):
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


# ---------------------------------------------------------------- test data
def load_fleurs(lang, n, work):
    """[{"file", "path", "ref", "seconds"}] for the first n unique utterances of the FLEURS test split."""
    from huggingface_hub import hf_hub_download

    d = LANG_DIRS[lang]
    kw = dict(repo_type="dataset", revision=FLEURS["revision"])
    tsv = hf_hub_download(FLEURS["repo"], f"data/{d}/test.tsv", **kw)
    picked, seen = [], set()
    for line in open(tsv, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if c[1] in seen:
            continue
        seen.add(c[1])
        picked.append({"file": c[1], "ref": c[2], "seconds": int(c[5]) / 16000})
        if len(picked) >= n:
            break
    tgz = hf_hub_download(FLEURS["repo"], f"data/{d}/audio/test.tar.gz", **kw)
    want = {p["file"] for p in picked}
    out_dir = os.path.join(work, lang)
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        got = 0
        for m in tf:
            b = os.path.basename(m.name)
            if b in want and m.isfile():
                with open(os.path.join(out_dir, b), "wb") as f:
                    f.write(tf.extractfile(m).read())
                got += 1
                if got == len(want):
                    break
    for p in picked:
        p["path"] = os.path.join(out_dir, p["file"])
    return [p for p in picked if os.path.exists(p["path"])]


def download_model(local_dir):
    """Download the pinned files and normalize the checkpoint's key names (see fix_checkpoint_keys)."""
    import shutil

    from huggingface_hub import hf_hub_download
    for f in MODEL_FILES:
        p = hf_hub_download(MODEL_ID, f, revision=MODEL_REVISION, local_dir=local_dir)
        if os.path.islink(p):            # make it a real file (we patch it, and MLflow refuses symlinked artifacts)
            real = os.path.realpath(p)
            os.unlink(p)
            shutil.copyfile(real, p)
    return fix_checkpoint_keys(os.path.join(local_dir, "model.safetensors"))


def _remap_key(k):
    import re
    k = re.sub(r"\.gating\.(\d+\.)?linear_(in|out)_weight$", lambda m: f".gating.{m.group(1) or ''}linear_{m.group(2)}.weight", k)
    return re.sub(r"\.self_attn\.out_proj_weight$", ".self_attn.out_proj.weight", k)


def fix_checkpoint_keys(path):
    """The v1.1 checkpoint names 166 tensors `gating.linear_in_weight` / `gating.linear_out_weight` /
    `self_attn.out_proj_weight`, while moshi 0.2.x (and LLM-jp-Moshi-v1, and Kyutai's moshiko) use
    `gating.linear_in.weight` / `.linear_out.weight` / `.out_proj.weight`, so moshi's strict loader rejects the file.
    After renaming, the 355 names and every shape match LLM-jp-Moshi-v1 exactly. The new names have the same length, so
    we rewrite only the safetensors header in place (no tensor data is touched). Returns the number of renamed keys."""
    import struct
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        new = {(k if k == "__metadata__" else _remap_key(k)): v for k, v in header.items()}
        renamed = sum(1 for k in header if k != "__metadata__" and _remap_key(k) != k)
        if renamed:
            b = json.dumps(new, separators=(",", ":")).encode()
            if len(b) > n:
                raise RuntimeError("renamed header does not fit")
            f.seek(8)
            f.write(b + b" " * (n - len(b)))
    return renamed


# ---------------------------------------------------------------- engine
class MoshiEngine:
    """LLM-jp-Moshi on Kyutai's `moshi` package (0.2.2), pinned files in `model_dir`.

    One persistent batch-1 streaming state (as moshi.server does) keeps the CUDA graphs warm; it is reset for every
    request. respond_batch() runs B sessions side by side in a temporary batch-B state (used for the throughput test).
    """

    def __init__(self, model_dir, device="cuda", seed=4242):
        import torch
        from moshi.models import LMGen, loaders

        self.torch = torch
        self.device = device
        info = loaders.CheckpointInfo.from_hf_repo(
            MODEL_ID, moshi_weights=os.path.join(model_dir, "model.safetensors"),
            mimi_weights=os.path.join(model_dir, "tokenizer-e351c8d8-checkpoint125.safetensors"),
            tokenizer=os.path.join(model_dir, "tokenizer_spm_32k_3.model"),
            config_path=os.path.join(model_dir, "config.json"))
        self.mimi = info.get_mimi(device=device)
        self.tok = info.get_text_tokenizer()
        self.lm = info.get_moshi(device=device, dtype=torch.bfloat16)
        self.lm_gen = LMGen(self.lm, **info.lm_gen_config)   # sampling defaults of moshi 0.2.2 (temp 0.8 / text 0.7)
        self.frame = int(self.mimi.sample_rate / self.mimi.frame_rate)   # 1920 samples = 80 ms
        self.seed = seed
        self.lock = threading.Lock()
        self._stack = None
        self._open1()

    def _open1(self):
        self._stack = ExitStack()
        self._stack.enter_context(self.mimi.streaming(1))
        self._stack.enter_context(self.lm_gen.streaming(1))

    def _close1(self):
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def _piece(self, tid):
        if tid in (0, 3):     # epad / pad tokens of the text stream
            return ""
        return self.tok.id_to_piece(tid).replace("\u2581", " ")

    def _loop(self, pcm, batch):
        """pcm: torch [B, 1, T] at 24 kHz (T multiple of frame). Returns (texts, audio np [B, T'], steps, sec)."""
        torch = self.torch
        texts = [[] for _ in range(batch)]
        outs = [[] for _ in range(batch)]
        first = True
        steps = 0
        torch.cuda.synchronize()
        t0 = time.time()
        for chunk in pcm.split(self.frame, dim=2):
            if chunk.shape[-1] != self.frame:
                break
            codes = self.mimi.encode(chunk)
            if first:   # the first slice must be seen by the transformer (same as moshi.run_inference)
                self.lm_gen.step(codes)
                first = False
            tokens = self.lm_gen.step(codes)
            steps += 1
            if tokens is None:
                continue
            o = self.mimi.decode(tokens[:, 1:]).float().cpu().numpy()   # [B, 1, 1920]
            t = tokens[:, 0, 0].cpu().tolist()   # tokens: [B, 1 + dep_q, 1] (text token first)
            for b in range(batch):
                outs[b].append(o[b, 0])
                texts[b].append(self._piece(t[b]))
        torch.cuda.synchronize()
        dt = time.time() - t0
        audio = [np.concatenate(x) if x else np.zeros(0, np.float32) for x in outs]
        return ["".join(x).strip() for x in texts], audio, steps, dt

    def _prepare(self, pcms, pad_sec):
        n = max(len(p) for p in pcms) + int(pad_sec * MOSHI_SR)
        n = (n // self.frame + 1) * self.frame
        arr = np.zeros((len(pcms), 1, n), np.float32)
        for i, p in enumerate(pcms):
            arr[i, 0, :len(p)] = p
        return self.torch.from_numpy(arr).to(self.device)

    def respond(self, pcm24, pad_sec=DEFAULT_PAD_SEC, seed=None):
        """One session (batch 1, persistent state). Returns a dict with text, audio (np float32 24 kHz) and timing."""
        torch = self.torch
        with self.lock, torch.no_grad():
            torch.manual_seed(self.seed if seed is None else seed)
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            x = self._prepare([pcm24], pad_sec)
            texts, audio, steps, dt = self._loop(x, 1)
        return self._result(texts[0], audio[0], len(pcm24), x.shape[-1], steps, dt)

    def respond_batch(self, pcms, pad_sec=DEFAULT_PAD_SEC, seed=None):
        """B sessions side by side in one batch-B state (throughput test)."""
        torch = self.torch
        B = len(pcms)
        with self.lock, torch.no_grad():
            torch.manual_seed(self.seed if seed is None else seed)
            self._close1()
            try:
                x = self._prepare(pcms, pad_sec)
                with self.mimi.streaming(B), self.lm_gen.streaming(B):
                    texts, audio, steps, dt = self._loop(x, B)
            finally:
                torch.cuda.empty_cache()
                self._open1()
        return [self._result(texts[i], audio[i], len(pcms[i]), x.shape[-1], steps, dt) for i in range(B)]

    def _result(self, text, audio, n_in, n_total, steps, dt):
        speech_end = n_in  # samples at 24 kHz; Moshi's output lags the input by ~2 frames
        return {"text": text, "audio": audio, "input_sec": round(n_in / MOSHI_SR, 3),
                "stream_sec": round(n_total / MOSHI_SR, 3), "output_sec": round(len(audio) / MOSHI_SR, 3),
                "steps": steps, "wall_sec": round(dt, 3), "ms_per_step": round(1000 * dt / max(steps, 1), 2),
                "rtf": round(dt / (n_total / MOSHI_SR), 4),
                "rms_all": round(rms(audio), 5), "rms_after_input": round(rms(audio[speech_end:]), 5)}

    def warmup(self):
        self.respond(np.zeros(MOSHI_SR * 2, np.float32), pad_sec=1.0, seed=0)
