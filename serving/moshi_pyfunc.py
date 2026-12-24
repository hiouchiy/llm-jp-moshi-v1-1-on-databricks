"""MLflow PyFunc for LLM-jp-Moshi-v1.1-base on Model Serving (custom model, GPU workload).

Request (dataframe_records):
  [{"audio_b64": "<base64 WAV/FLAC (any rate, mono or stereo)>", "pad_silence_sec": 4.0, "seed": 0,
    "return_audio": true}]
Response (predictions):
  [{"text": "<Moshi's text stream>", "audio_b64": "<base64 WAV 24 kHz mono>" | null, "input_sec": 5.1,
    "output_sec": 9.0, "ms_per_step": 60.1, "rtf": 0.75, "latency_sec": 6.9, "error": null}]
Rows are processed one by one (one Moshi session at a time per replica; the GPU state is reset for each row).
"""
import base64
import os
import threading
import time

import mlflow
import pandas as pd


class MoshiPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import moshi_common as C

        self.C = C
        model_dir = context.artifacts["model_dir"] if context is not None else os.environ["MOSHI_MODEL_DIR"]
        self.engine = C.MoshiEngine(model_dir)
        # Model Serving allows 300 s for load_context: the first steps capture CUDA graphs, so warm up in the
        # background and let the first request wait on the engine lock if it arrives early.
        self.ready = threading.Event()
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self):
        try:
            self.engine.warmup()
        finally:
            self.ready.set()

    def predict(self, context, model_input, params=None):
        df = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame(model_input)
        out = []
        for r in df.to_dict(orient="records"):
            rec = {"text": None, "audio_b64": None, "input_sec": None, "output_sec": None, "ms_per_step": None,
                   "rtf": None, "latency_sec": None, "error": None}
            t = time.time()
            try:
                self.ready.wait(timeout=600)
                x, sr = self.C.read_audio(base64.b64decode(r["audio_b64"]))
                if len(x) / sr > 120:
                    raise ValueError("audio longer than 120 s")
                pad = r.get("pad_silence_sec")
                pad = self.C.DEFAULT_PAD_SEC if pad is None or pd.isna(pad) else min(max(float(pad), 0.0), 30.0)
                seed = r.get("seed")
                res = self.engine.respond(self.C.to_24k(x, sr), pad_sec=pad,
                                          seed=None if seed is None or pd.isna(seed) else int(seed))
                rec.update({k: res[k] for k in ("text", "input_sec", "output_sec", "ms_per_step", "rtf")})
                ra = r.get("return_audio")
                if ra is None or (not isinstance(ra, str) and pd.isna(ra)) or bool(ra):
                    rec["audio_b64"] = base64.b64encode(self.C.wav_bytes(res["audio"])).decode()
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:300]
            rec["latency_sec"] = round(time.time() - t, 3)
            out.append(rec)
        return pd.DataFrame(out)
