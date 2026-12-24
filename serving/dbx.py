"""Tiny helpers around the Databricks CLI (standard library only)."""
import configparser
import json
import os
import subprocess
import time
import urllib.error
import urllib.request


def cli(profile, *args, check=True):
    r = subprocess.run(["databricks", *args, "--profile", profile, "-o", "json"], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"databricks {' '.join(args[:3])} failed: {r.stderr.strip()[-800:]}")
    try:
        return json.loads(r.stdout) if r.stdout.strip() else {}
    except ValueError:
        return {"raw": r.stdout}


def host(profile):
    cfg = configparser.ConfigParser()
    cfg.read(os.path.expanduser("~/.databrickscfg"))
    return cfg[profile]["host"].rstrip("/")


_tok = {"v": None, "t": 0}


def token(profile):
    if not _tok["v"] or time.time() - _tok["t"] > 600:
        out = subprocess.run(["databricks", "auth", "token", "--profile", profile],
                             capture_output=True, text=True, check=True).stdout
        _tok.update(v=json.loads(out)["access_token"], t=time.time())
    return _tok["v"]


def rest(profile, method, path, body=None, timeout=600):
    req = urllib.request.Request(host(profile) + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token(profile)}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:2000]}
