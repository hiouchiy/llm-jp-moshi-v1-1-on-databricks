"""Rename the 166 tensors of LLM-jp-Moshi-v1.1 that moshi 0.2.x's strict loader rejects
(`gating.linear_in_weight` -> `gating.linear_in.weight`, `self_attn.out_proj_weight` -> `self_attn.out_proj.weight`).
The new names have the same length, so only the safetensors header is rewritten in place (tensor data untouched).
Same logic as common/moshi_common.py in the verification repo. Stdlib only."""
import json
import re
import struct
import sys


def remap(k):
    k = re.sub(r"\.gating\.(\d+\.)?linear_(in|out)_weight$", lambda m: f".gating.{m.group(1) or ''}linear_{m.group(2)}.weight", k)
    return re.sub(r"\.self_attn\.out_proj_weight$", ".self_attn.out_proj.weight", k)


def fix(path):
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        renamed = sum(1 for k in header if k != "__metadata__" and remap(k) != k)
        if renamed:
            new = {(k if k == "__metadata__" else remap(k)): v for k, v in header.items()}
            b = json.dumps(new, separators=(",", ":")).encode()
            if len(b) > n:
                raise RuntimeError("renamed header does not fit")
            f.seek(8)
            f.write(b + b" " * (n - len(b)))
    return renamed, len(header) - ("__metadata__" in header)


if __name__ == "__main__":
    r, total = fix(sys.argv[1])
    print(f"renamed {r} of {total} tensor names")
