"""LLM-jp-Moshi-v1.1-base on Databricks AI Runtime: smoke tests, benchmark and (STAGE=register) UC registration.

Runs on AI Runtime through air/workload.yaml (moshi 0.2.2 is installed there; see README「追加インストール」).
Env: STAGE=verify|register, UC_MODEL (<catalog>.<schema>.<name>, for register), N_BENCH (default 16),
     RESULTS_DIR (optional), ASR_CHECK=1|0 (Whisper transcription of the generated speech, default 1)
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "common"), os.path.join(REPO, "serving")]
import moshi_common as C  # noqa: E402

CONC = [1, 4, 16]
BATCHES = [1, 2, 4, 8]
PAD = C.DEFAULT_PAD_SEC


class GpuPeak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            out = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                                 shell=True, capture_output=True, text=True).stdout.split()
            if out:
                self.peak = max(self.peak, max(int(x) for x in out))
            time.sleep(1)


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for p in ["moshi", "torch", "torchaudio", "numpy", "safetensors", "sentencepiece", "einops", "huggingface-hub",
              "soundfile", "scipy", "transformers", "mlflow", "mlflow-skinny", "databricks-sdk", "pandas",
              "bitsandbytes"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def short(r):
    return {k: r[k] for k in ("text", "input_sec", "stream_sec", "output_sec", "steps", "wall_sec", "ms_per_step",
                              "rtf", "rms_all", "rms_after_input")}


def main():
    res = {"model_id": C.MODEL_ID, "revision": C.MODEL_REVISION, "started_at": C.now_jst(),
           "environment": os.environ.get("AIR_ENVIRONMENT"), "stage": os.environ.get("STAGE", "verify"),
           "status": "FAIL", "tests": [], "metrics": {}, "benchmark": {}, "registered": None, "errors": [],
           "extra_dependencies": [x for x in os.environ.get("EXTRA_DEPS", "").split(";") if x],
           "settings": {"pad_silence_sec": PAD, "sampling": "moshi 0.2.2 LMGen defaults (temp 0.8, temp_text 0.7, "
                        "top_k 250, top_k_text 25)", "dtype": "bfloat16", "seed": 4242}}
    res["engine"] = versions()
    res["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
                                shell=True, capture_output=True, text=True).stdout.strip()
    C.log("ENV", res["engine"], res["gpu"])
    gpu = GpuPeak()
    gpu.start()
    work = tempfile.mkdtemp(dir="/local_disk0" if os.path.isdir("/local_disk0") else None)
    model_dir = os.path.join(work, "llm-jp-moshi-v1.1-base")
    try:
        t = time.time()
        res["checkpoint_keys_renamed"] = C.download_model(model_dir)
        res["metrics"]["download_sec"] = round(time.time() - t, 1)
        C.log("DOWNLOADED", res["metrics"]["download_sec"])
        if res["stage"] == "register":
            ja = C.load_fleurs("ja", 2, os.path.join(work, "fleurs"))
            res["status"] = "NOT_TESTED"
            register(res, model_dir, ja, work)
        else:
            verify(res, model_dir, work)
    except Exception:  # noqa: BLE001
        import traceback
        res["errors"].append(traceback.format_exc()[-4000:])
    finally:
        gpu.stop = True
        res["metrics"]["gpu_mem_peak_mib"] = gpu.peak or None
    res["finished_at"] = C.now_jst()
    text = C.dump(res)
    C.log("===RESULT_JSON_BEGIN===")
    C.log(text)
    C.log("===RESULT_JSON_END===")
    if os.environ.get("RESULTS_DIR"):
        os.makedirs(os.environ["RESULTS_DIR"], exist_ok=True)
        open(os.path.join(os.environ["RESULTS_DIR"], "air_run.json"), "w").write(text)


def verify(res, model_dir, work):
    import numpy as np
    import torch

    n = int(os.environ.get("N_BENCH", "16"))
    t = time.time()
    ja = C.load_fleurs("ja", n, os.path.join(work, "fleurs"))
    en = C.load_fleurs("en", 1, os.path.join(work, "fleurs"))
    pcm = [C.to_24k(*C.read_audio(x["path"])) for x in ja]
    pcm_en = [C.to_24k(*C.read_audio(x["path"])) for x in en]
    res["test_data"] = {"dataset": "google/fleurs (CC-BY-4.0)", "revision": C.FLEURS["revision"], "split": "test",
                        "ja_clips": len(ja), "en_clips": len(en), "ja_audio_sec": round(sum(x["seconds"] for x in ja), 1),
                        "load_sec": round(time.time() - t, 1)}
    C.log("DATA", res["test_data"])

    t = time.time()
    eng = C.MoshiEngine(model_dir)
    torch.cuda.synchronize()
    res["metrics"]["load_sec"] = round(time.time() - t, 1)
    t = time.time()
    eng.warmup()
    res["metrics"]["warmup_sec"] = round(time.time() - t, 1)
    res["metrics"]["torch_alloc_after_load_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    C.log("LOADED", res["metrics"])
    outs_dir = os.path.join(work, "outputs")
    os.makedirs(outs_dir, exist_ok=True)
    gen = {}

    def test(name, fn, check, informational=False):
        rec = {"name": name, "passed": False, "informational": informational, "detail": None, "error": None}
        try:
            out = fn()
            rec["detail"] = out
            rec["passed"] = bool(check(out))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:800]
        C.log(C.dump(rec))
        res["tests"].append(rec)
        return rec

    def reply(i, src, refs, tag):
        r = eng.respond(src[i], pad_sec=PAD)
        path = os.path.join(outs_dir, f"{tag}{i}.wav")
        open(path, "wb").write(C.wav_bytes(r["audio"]))
        gen[f"{tag}{i}"] = {"path": path, "input_sec": r["input_sec"], "text": r["text"]}
        d = short(r)
        d["user_ref"] = refs[i]["ref"][:100]
        d["text"] = d["text"][:200]
        return d

    ok_reply = lambda o: o["rms_after_input"] > 0.003 and C.has_japanese(o["text"])  # noqa: E731
    for i in range(3):
        test(f"ja_reply_{i}", lambda i=i: reply(i, pcm, ja, "ja"), ok_reply)
    test("ja_reply_0_again_after_reset", lambda: reply(0, pcm, ja, "jaR"), ok_reply)
    rr = [x["detail"] for x in res["tests"] if x["detail"]]
    test("realtime_capable", lambda: {"mean_ms_per_step": round(sum(x["ms_per_step"] for x in rr) / max(len(rr), 1), 2),
                                      "budget_ms_per_step": 80.0},
         lambda o: o["mean_ms_per_step"] < 80.0)

    def long_input():
        x = np.concatenate([np.concatenate([p, np.zeros(int(0.5 * C.MOSHI_SR), np.float32)]) for p in pcm[:6]])
        r = eng.respond(x, pad_sec=PAD)
        return short(r) | {"text": r["text"][:200]}

    test("ja_long_input_60s_class", long_input, lambda o: o["rms_after_input"] > 0.003 and C.has_japanese(o["text"]))
    test("en_reply_info", lambda: reply(0, pcm_en, en, "en"), lambda o: True, informational=True)

    # ---- benchmark 1: one session at a time (what one replica of the PyFunc does), concurrency sweep
    clips = pcm[:n]
    stream_sec = sum(len(p) / C.MOSHI_SR + PAD for p in clips)
    for conc in CONC:
        def one(p):
            t0 = time.time()
            try:
                eng.respond(p, pad_sec=PAD)
                return time.time() - t0, None
            except Exception as e:  # noqa: BLE001
                return time.time() - t0, f"{type(e).__name__}: {e}"[:200]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            o = list(ex.map(one, clips))
        wall = time.time() - t0
        lat = [x[0] for x in o if not x[1]]
        rec = {"concurrency": conc, "clips": len(clips), "stream_audio_sec": round(stream_sec, 1),
               "wall_sec": round(wall, 2), "rtfx": round(stream_sec / wall, 3), "req_per_sec": round(len(lat) / wall, 3),
               "latency_p50_sec": C.pct(lat, 50), "latency_p95_sec": C.pct(lat, 95),
               "error_rate": round(sum(1 for x in o if x[1]) / len(o), 4), "sample_errors": list({x[1] for x in o if x[1]})[:3]}
        C.log("BENCH_SESSIONS", rec)
        res["benchmark"].setdefault("sessions_one_at_a_time", []).append(rec)

    # ---- benchmark 2: B sessions side by side on the GPU (batch-B streaming state)
    for bs in BATCHES:
        lat, err, steps_ms = [], 0, []
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        for i in range(0, len(clips), bs):
            chunk = clips[i:i + bs]
            t = time.time()
            try:
                rs = eng.respond_batch(chunk, pad_sec=PAD)
                steps_ms.append(rs[0]["ms_per_step"])
            except Exception as e:  # noqa: BLE001
                err += len(chunk)
                res["benchmark"].setdefault("batch_errors", []).append(f"batch {bs}: {type(e).__name__}: {e}"[:300])
                torch.cuda.empty_cache()
                break
            lat.append(time.time() - t)
        wall = time.time() - t0
        processed = len(lat) * bs
        rec = {"batch_size": bs, "clips_processed": min(processed, len(clips)), "wall_sec": round(wall, 2),
               "rtfx": round(sum(len(p) / C.MOSHI_SR + PAD for p in clips[:min(processed, len(clips))]) / wall, 3) if lat else None,
               "ms_per_step_p50": C.pct(steps_ms, 50), "realtime_per_session": (C.pct(steps_ms, 50) or 1e9) < 80.0,
               "call_latency_p50_sec": C.pct(lat, 50), "error": err > 0,
               "torch_peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        C.log("BENCH_BATCH", rec)
        res["benchmark"].setdefault("sessions_batched", []).append(rec)
        if err:
            break
    res["metrics"]["torch_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    # ---- light sanity check of the generated speech: transcribe it with Whisper and compare with the text stream
    del eng
    torch.cuda.empty_cache()
    if os.environ.get("ASR_CHECK", "1") == "1":
        test("asr_of_generated_speech_info", lambda: asr_check(gen), lambda o: True, informational=True)

    scored = [x for x in res["tests"] if not x["informational"]]
    ok = sum(x["passed"] for x in scored)
    res["status"] = "PASS" if ok == len(scored) else ("PARTIAL" if ok else "FAIL")


def asr_check(gen):
    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   revision=os.environ.get("WHISPER_REV", "main"), dtype=torch.float16, device="cuda:0")
    out = []
    for k, g in gen.items():
        if not k.startswith("ja"):
            continue
        x, sr = C.read_audio(g["path"])
        h = asr({"raw": x, "sampling_rate": sr}, generate_kwargs={"language": "ja"}, return_timestamps=True)["text"]
        a, b = C_norm(g["text"]), C_norm(h)
        out.append({"clip": k, "text_stream": g["text"][:150], "whisper": h[:150],
                    "cer_text_vs_whisper": round(edit(a, b) / len(a), 3) if a else None})
    return out


def C_norm(s):
    import unicodedata
    s = unicodedata.normalize("NFKC", s or "")
    return "".join(ch for ch in s if not ch.isspace() and unicodedata.category(ch)[0] not in ("P", "S"))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def register(res, model_dir, ja, work):
    """Save the PyFunc locally, load + predict it in a clean process, then log it and register it to UC."""
    import mlflow
    import pandas as pd
    from mlflow.models import ModelSignature
    from mlflow.types.schema import ColSpec, Schema

    import moshi_pyfunc
    b64 = base64.b64encode(open(ja[0]["path"], "rb").read()).decode()
    example = pd.DataFrame([{"audio_b64": b64, "pad_silence_sec": 2.0, "seed": 0, "return_audio": True}])
    # Only audio_b64 is required; the other request fields are optional (infer_signature would make them required).
    sig = ModelSignature(
        inputs=Schema([ColSpec("string", "audio_b64"), ColSpec("double", "pad_silence_sec", required=False),
                       ColSpec("long", "seed", required=False), ColSpec("boolean", "return_audio", required=False)]),
        outputs=Schema([ColSpec("string", "text", required=False), ColSpec("string", "audio_b64", required=False),
                        ColSpec("double", "input_sec", required=False), ColSpec("double", "output_sec", required=False),
                        ColSpec("double", "ms_per_step", required=False), ColSpec("double", "rtf", required=False),
                        ColSpec("double", "latency_sec", required=False), ColSpec("string", "error", required=False)]))
    kw = dict(python_model=moshi_pyfunc.MoshiPyfunc(), artifacts={"model_dir": model_dir},
              code_paths=[os.path.join(REPO, "serving", "moshi_pyfunc.py"), os.path.join(REPO, "common", "moshi_common.py")],
              signature=sig)
    saved = os.path.join(work, "saved_pyfunc")
    t = time.time()
    mlflow.pyfunc.save_model(saved, **kw)
    res["metrics"]["save_model_sec"] = round(time.time() - t, 1)
    ex_path = os.path.join(work, "example.json")
    # Same as a dataframe_records request: JSON records -> pd.DataFrame (pd.read_json would turn 2.0 into int64,
    # which the double column of the signature rejects).
    json.dump(example.to_dict(orient="records"), open(ex_path, "w"))
    check = (
        "import json,time,pandas as pd,mlflow;t=time.time();m=mlflow.pyfunc.load_model(%r);lt=time.time()-t;"
        "df=pd.DataFrame(json.load(open(%r)));t=time.time();o=m.predict(df).to_dict(orient='records')[0];"
        "print('CLEAN_LOAD',json.dumps({'load_sec':round(lt,1),'predict_sec':round(time.time()-t,1),"
        "'text':(o['text'] or '')[:120],'error':o['error'],'has_audio':bool(o['audio_b64']),'ms_per_step':o['ms_per_step']},"
        "ensure_ascii=False))" % (saved, ex_path))
    t = time.time()
    p = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, timeout=1800)
    line = [x for x in p.stdout.splitlines() if x.startswith("CLEAN_LOAD")]
    res["pyfunc_clean_process_check"] = json.loads(line[-1][len("CLEAN_LOAD "):]) if line else {
        "returncode": p.returncode, "stderr_tail": p.stderr[-3000:]}
    res["metrics"]["clean_check_sec"] = round(time.time() - t, 1)
    C.log("PYFUNC_CHECK", res["pyfunc_clean_process_check"])
    chk = res["pyfunc_clean_process_check"]
    if not line or chk.get("error") or not chk.get("has_audio"):
        raise RuntimeError(f"clean-process PyFunc check failed: {str(chk)[:1500]}")
    mlflow.set_registry_uri("databricks-uc")
    t = time.time()
    info = mlflow.pyfunc.log_model(name="llm_jp_moshi_v1_1", **kw)
    res["metrics"]["log_model_sec"] = round(time.time() - t, 1)
    from mlflow.utils.env_pack import EnvPackConfig
    t = time.time()
    mv = mlflow.register_model(info.model_uri, os.environ["UC_MODEL"],
                               env_pack=EnvPackConfig(name="databricks_model_serving", install_dependencies=False))
    res["metrics"]["register_sec"] = round(time.time() - t, 1)
    res["registered"] = {"uc_model_name": os.environ["UC_MODEL"].split(".")[-1], "version": str(mv.version),
                         "packaging": "env_pack", "mlflow": mlflow.__version__}
    C.log("REGISTERED", res["registered"])


if __name__ == "__main__":
    main()
