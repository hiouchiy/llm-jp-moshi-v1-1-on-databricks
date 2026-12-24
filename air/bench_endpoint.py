"""Model Serving check for LLM-jp-Moshi-v1.1-base: smoke tests and the same concurrency sweep (1/4/16) as AI Runtime.

Runs on AI Runtime (client only; no model is loaded). Env: ENDPOINT_NAME, WORKLOAD_TYPE, N_BENCH (default 16)
The workspace host and token come from the run's own credentials (databricks-sdk); nothing is hard-coded.
"""
import base64
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import moshi_common as C  # noqa: E402
from databricks.sdk import WorkspaceClient  # noqa: E402

w = WorkspaceClient()
HOST = w.config.host.rstrip("/")
EP = os.environ["ENDPOINT_NAME"]
CONC = [1, 4, 16]
PAD = C.DEFAULT_PAD_SEC


def token():
    return w.config.authenticate()["Authorization"].removeprefix("Bearer ")


def call(rows, timeout=900):
    body = {"dataframe_records": rows}
    req = urllib.request.Request(f"{HOST}/serving-endpoints/{EP}/invocations", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token()}"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())["predictions"], time.time() - t
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}") from None


def audio_rms_after(pred, input_sec):
    if not pred.get("audio_b64"):
        return None, None
    x, sr = C.read_audio(base64.b64decode(pred["audio_b64"]))
    return round(C.rms(x[int(input_sec * sr):]), 5), round(len(x) / sr, 2)


def main():
    res = {"endpoint_workload": os.environ.get("WORKLOAD_TYPE"), "started_at": C.now_jst(), "tests": [],
           "benchmark": [], "errors": [], "settings": {"pad_silence_sec": PAD, "seed": "server default (4242)"}}
    n = int(os.environ.get("N_BENCH", "16"))
    work = tempfile.mkdtemp()
    ja = C.load_fleurs("ja", n, work)
    en = C.load_fleurs("en", 1, work)
    b64 = [base64.b64encode(open(x["path"], "rb").read()).decode() for x in ja]
    t0 = time.time()
    while True:   # warm-up (scale-to-zero may have parked the endpoint)
        try:
            p, lat = call([{"audio_b64": b64[0], "pad_silence_sec": 1.0}])
            res["warmup_sec"] = round(time.time() - t0, 1)
            res["warmup_error"] = p[0]["error"]
            break
        except Exception as e:  # noqa: BLE001
            if time.time() - t0 > 1800:
                res["errors"].append(f"warmup: {e}"[:300])
                break
            time.sleep(20)

    def test(name, fn, check, informational=False):
        rec = {"name": name, "passed": False, "informational": informational, "detail": None, "error": None}
        try:
            rec["detail"] = fn()
            rec["passed"] = bool(check(rec["detail"]))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:400]
        C.log(C.dump(rec))
        res["tests"].append(rec)

    def reply(clip_b64, ref, input_sec):
        p, lat = call([{"audio_b64": clip_b64, "pad_silence_sec": PAD}])
        r = p[0]
        ra, dur = audio_rms_after(r, input_sec)
        return {"user_ref": ref[:100], "text": (r["text"] or "")[:200], "error": r["error"], "latency_sec": round(lat, 3),
                "server_ms_per_step": r["ms_per_step"], "rtf": r["rtf"], "output_sec": dur, "rms_after_input": ra}

    ok = lambda o: not o["error"] and (o["rms_after_input"] or 0) > 0.003 and C.has_japanese(o["text"])  # noqa: E731
    for i in range(3):
        test(f"ja_reply_{i}", lambda i=i: reply(b64[i], ja[i]["ref"], ja[i]["seconds"]), ok)
    en_b64 = base64.b64encode(open(en[0]["path"], "rb").read()).decode()
    test("en_reply_info", lambda: reply(en_b64, en[0]["ref"], en[0]["seconds"]), lambda o: True, informational=True)
    test("text_only_response", lambda: call([{"audio_b64": b64[1], "return_audio": False}])[0][0],
         lambda o: not o["error"] and o["audio_b64"] is None and C.has_japanese(o["text"]))
    test("bad_audio_rejected", lambda: call([{"audio_b64": "bm90IGF1ZGlv"}])[0][0],
         lambda o: o["error"] and not o["audio_b64"])

    stream_sec = sum(x["seconds"] + PAD for x in ja)
    for conc in CONC:   # one clip per request, `conc` requests in flight
        def one(a):
            t = time.time()
            try:
                p, _ = call([{"audio_b64": a, "pad_silence_sec": PAD}])
                return time.time() - t, p[0]["error"], p[0]["ms_per_step"]
            except Exception as e:  # noqa: BLE001
                return time.time() - t, str(e)[:200], None
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            outs = list(ex.map(one, b64))
        wall = time.time() - t0
        lat = [o[0] for o in outs if not o[1]]
        steps = [o[2] for o in outs if o[2]]
        rec = {"concurrency": conc, "clips": len(b64), "stream_audio_sec": round(stream_sec, 1), "wall_sec": round(wall, 2),
               "rtfx": round(stream_sec / wall, 3), "req_per_sec": round(len(lat) / wall, 3),
               "latency_p50_sec": C.pct(lat, 50), "latency_p95_sec": C.pct(lat, 95),
               "server_ms_per_step_p50": C.pct(steps, 50),
               "error_rate": round(sum(1 for o in outs if o[1]) / len(outs), 4),
               "sample_errors": list({o[1] for o in outs if o[1]})[:3]}
        C.log("BENCH", rec)
        res["benchmark"].append(rec)
    scored = [t for t in res["tests"] if not t["informational"]]
    okc = sum(t["passed"] for t in scored)
    res["status"] = "PASS" if okc == len(scored) else ("PARTIAL" if okc else "FAIL")
    res["finished_at"] = C.now_jst()
    C.log("===RESULT_JSON_BEGIN===\n" + C.dump(res) + "\n===RESULT_JSON_END===")


main()
