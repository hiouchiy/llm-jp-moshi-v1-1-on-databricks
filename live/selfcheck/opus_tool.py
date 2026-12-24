"""Encode a test utterance for the live self-check (run on the GPU node, needs sphn + numpy).
Usage: python opus_tool.py IN.wav OUT.chunks PAD_SEC
24 kHz mono 16-bit wav + PAD_SEC of silence -> one length-prefixed Ogg Opus chunk per 80 ms frame, i.e. what a
browser client streams to moshi.server. Send the chunks with ws_probe.py --chunks OUT.chunks."""
import struct
import sys
import wave

import numpy as np
import sphn

SR, FRAME = 24000, 1920


def encode(src, dst, pad_sec):
    with wave.open(src) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2), "need 24 kHz mono s16 wav"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    pcm = np.concatenate([pcm, np.zeros(int(pad_sec * SR), np.float32)])
    w = sphn.OpusStreamWriter(SR)
    n = len(pcm) // FRAME
    with open(dst, "wb") as f:
        for i in range(n):
            r = w.append_pcm(pcm[i * FRAME:(i + 1) * FRAME])
            b = bytes(r) if isinstance(r, (bytes, bytearray)) else w.read_bytes()
            f.write(struct.pack("<I", len(b)) + b)
    print(f"{n} frames ({n * FRAME / SR:.2f} s), sphn {getattr(sphn, '__version__', '?')}")


if __name__ == "__main__":
    encode(sys.argv[1], sys.argv[2], float(sys.argv[3]))
