"""Stdlib-only WebSocket client for moshi.server's /api/chat, run on the laptop through the SSH port forward.
1) opens the socket and waits for the server's handshake byte (0x00),
2) measures WebSocket ping/pong round trips (laptop -> SSH tunnel -> GPU node -> back),
3) optionally streams pre-encoded Ogg Opus chunks in real time (one per 80 ms, as a browser would), records Moshi's
   audio (kind 0x01) and text (kind 0x02) with arrival times, and keeps pinging meanwhile."""
import argparse
import base64
import json
import os
import socket
import statistics
import struct
import threading
import time


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q / 100 * len(xs)))], 1) if xs else None


class WS:
    def __init__(self, host, port, path):
        self.s = socket.create_connection((host, port), timeout=15)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            c = self.s.recv(4096)
            if not c:
                raise RuntimeError("connection closed during the HTTP upgrade")
            buf += c
        head, self.buf = buf.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n")[0].decode(errors="replace")
        if " 101 " not in status:
            raise RuntimeError(f"upgrade refused: {status}")
        self.s.settimeout(None)
        self.lock = threading.Lock()

    def send(self, op, payload=b""):
        mask, n = os.urandom(4), len(payload)
        hdr = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else
                                    bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else
                                    bytes([0x80 | 127]) + struct.pack(">Q", n))
        body = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        with self.lock:
            self.s.sendall(hdr + mask + body)

    def _read(self, n):
        while len(self.buf) < n:
            c = self.s.recv(65536)
            if not c:
                raise EOFError
            self.buf += c
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def frame(self):
        b0, b1 = self._read(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._read(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._read(8))[0]
        return b0 & 0x0F, self._read(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8998)
    ap.add_argument("--path", default="/api/chat")
    ap.add_argument("--pings", type=int, default=30)
    ap.add_argument("--chunks", help="length-prefixed Ogg Opus chunks (remote/opus_tool.py encode)")
    ap.add_argument("--out-audio", default="moshi_reply.ogg")
    ap.add_argument("--out-json", default="probe.json")
    a = ap.parse_args()

    t_conn = time.perf_counter()
    ws = WS("localhost", a.port, a.path)
    t_up = time.perf_counter()
    res = {"upgrade_ms": round((t_up - t_conn) * 1000, 1)}
    pings, pongs, events = {}, {}, []
    first = threading.Event()
    done = threading.Event()
    audio = bytearray()
    t0 = [None]

    def reader():
        try:
            while True:
                op, data = ws.frame()
                now = time.perf_counter()
                if op == 0xA:
                    pongs[struct.unpack(">I", data)[0]] = now
                elif op == 0x9:
                    ws.send(0xA, data)
                elif op == 0x8:
                    break
                elif op == 0x2 and data:
                    if data[0] == 0 and not first.is_set():
                        res["handshake_ms"] = round((now - t_up) * 1000, 1)
                        first.set()
                    elif data[0] == 1:
                        audio.extend(data[1:])
                        events.append((now, "a", len(data) - 1))
                    elif data[0] == 2:
                        events.append((now, "t", data[1:].decode("utf-8", "replace")))
        except (EOFError, OSError):
            pass
        done.set()

    threading.Thread(target=reader, daemon=True).start()
    if not first.wait(120):
        raise SystemExit("no handshake from the server within 120 s")

    def ping(i):
        pings[i] = time.perf_counter()
        ws.send(0x9, struct.pack(">I", i))

    for i in range(a.pings):           # idle round trips
        ping(i)
        time.sleep(0.2)
    time.sleep(1)
    idle = [(pongs[i] - pings[i]) * 1000 for i in range(a.pings) if i in pongs]
    res["rtt_idle_ms"] = {"n": len(idle), "p50": pct(idle, 50), "p95": pct(idle, 95), "min": pct(idle, 0)}

    if a.chunks:
        raw = open(a.chunks, "rb").read()
        chunks, o = [], 0
        while o < len(raw):
            n = struct.unpack("<I", raw[o:o + 4])[0]
            chunks.append(raw[o + 4:o + 4 + n]); o += 4 + n
        t0[0] = start = time.perf_counter()
        k = 1000
        sent = []
        for i, c in enumerate(chunks):
            target = start + i * 0.08
            while time.perf_counter() < target:
                time.sleep(0.002)
            if c:
                ws.send(0x2, b"\x01" + c)
            sent.append(time.perf_counter())
            if i % 6 == 0:             # ~2 pings per second while audio flows
                ping(k); k += 1
        t_last = time.perf_counter()
        time.sleep(3)
        busy = [(pongs[i] - pings[i]) * 1000 for i in range(1000, k) if i in pongs]
        res["rtt_streaming_ms"] = {"n": len(busy), "p50": pct(busy, 50), "p95": pct(busy, 95)}
        aud = [e for e in events if e[1] == "a" and e[0] >= start]   # the Ogg header page arrives right after the handshake
        txt = [e for e in events if e[1] == "t"]
        res["sent_sec"] = round(len(chunks) * 0.08, 2)
        res["audio_msgs"] = len(aud)
        res["audio_bytes"] = len(audio)
        res["first_audio_after_start_ms"] = round((aud[0][0] - start) * 1000, 1) if aud else None
        res["last_audio_after_last_send_ms"] = round((aud[-1][0] - t_last) * 1000, 1) if aud else None
        gaps = [(b[0] - a_[0]) * 1000 for a_, b in zip(aud, aud[1:])]
        res["audio_gap_ms"] = {"p50": pct(gaps, 50), "p95": pct(gaps, 95), "max": pct(gaps, 100)} if gaps else None
        lag = [(aud[j][0] - sent[j]) * 1000 for j in range(min(len(aud), len(sent)))]
        res["frame_lag_ms"] = {"p50": pct(lag, 50), "p95": pct(lag, 95), "max": pct(lag, 100),
                               "first_2s_p50": pct(lag[:25], 50), "last_2s_p50": pct(lag[-25:], 50)} if lag else None
        res["text"] = "".join(e[2] for e in txt)
        res["text_timeline"] = [[round(e[0] - start, 2), e[2]] for e in txt]
        open(a.out_audio, "wb").write(audio)
    ws.send(0x8, struct.pack(">H", 1000))
    done.wait(5)
    json.dump(res, open(a.out_json, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "text_timeline"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
