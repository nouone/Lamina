"""Audit a derived GGUF against the file it claims to derive from: metadata (the chat template byte for byte), the
tensor layout, and every tensor's bytes (SHA-256), so that a re-upload's changes are exactly the ones it states.

    python tools/gguf_audit.py BASE.gguf DERIVED.gguf [--layers 8-33] [--allow-mtp] [--budget SECONDS]

Hashing is resumable: each run hashes for at most --budget seconds (default: no limit) and keeps what it hashed in
DERIVED.audit-state.json, so a long audit can run in parts. When every tensor is hashed it writes the verdict to
DERIVED.audit.json, and DERIVED.audit-ok only when it passes:
  * every metadata key and value is the base's, but general.* naming keys;
  * the chat template is byte-identical (a GGUF's one place for hidden instructions or a template-engine exploit);
  * the tensor names, shapes and types are the base's;
  * the tensors whose bytes differ are all in the claimed layers (blk.N for N in --layers), plus blk.<last> (the MTP
    block) with --allow-mtp.
Reads only; the model files are opened read-only.  Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
NAMING = re.compile(r"^general\.(name|basename|finetune|description|author|organization|url|repo_url|source\..*|"
                    r"base_model\..*|tags|license.*|quantized_by|size_label|version)$")
SUSPICIOUS = [r"__\w+__", r"\bimport\b", r"\bos\.", r"popen", r"subprocess", r"\beval\b", r"\bexec\b", r"globals",
              r"https?://", r"\bcycler\b", r"\bjoiner\b", r"\blipsum\b", r"\bself\.", r"\.mro\b", r"\bconfig\b",
              r"ignore (all |any )?(previous|prior)", r"do not (tell|reveal|mention)", r"secret"]


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def read_val(f, t):
    if t == 8:
        return read_str(f)
    if t == 9:
        at, n = struct.unpack("<IQ", f.read(12))
        h = hashlib.sha256()
        if at == 8:
            for _ in range(n):
                h.update(read_str(f).encode() + b"\0")
        elif at == 9:
            raise ValueError("nested arrays are not read")
        else:
            h.update(f.read(SIZES[at] * n))
        return f"<array type {at} x{n} sha256 {h.hexdigest()}>"
    return struct.unpack("<" + FMT[t], f.read(SIZES[t]))[0]


def header(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF")
        _version, nt, nk = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(nk):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            meta[k] = read_val(f, t)
        tensors = []
        for _ in range(nt):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            shape = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ty, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "shape": shape, "type": ty, "off": off})
        align = meta.get("general.alignment", 32)
        base = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(tensors, key=lambda t: t["off"])
    for i, t in enumerate(order):   # each tensor's bytes: to the next one's offset (padding included, as written)
        end = order[i + 1]["off"] if i + 1 < len(order) else size - base
        t["start"], t["len"] = base + t["off"], end - t["off"]
    return meta, tensors


def hash_range(f, start, n):
    h = hashlib.sha256()
    f.seek(start)
    while n > 0:
        c = f.read(min(n, 1 << 24))
        if not c:
            break
        h.update(c)
        n -= len(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("derived")
    ap.add_argument("--layers", default="8-33", help="the layers the derived file says it changed (a-b)")
    ap.add_argument("--allow-mtp", action="store_true", help="the MTP block (blk.<last>) may differ too")
    ap.add_argument("--budget", type=float, default=0, help="seconds to hash this run (0: all)")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-"))
    t0 = time.time()
    bm, bt = header(a.base)
    dm, dt = header(a.derived)
    problems, notes = [], []

    # ---- metadata
    for k in sorted(set(bm) | set(dm)):
        if bm.get(k) == dm.get(k):
            continue
        if NAMING.match(k):
            notes.append(f"metadata {k}: {bm.get(k)!r} -> {dm.get(k)!r}")
        elif k not in dm:
            problems.append(f"metadata {k}: removed")
        elif k not in bm:
            problems.append(f"metadata {k}: added ({str(dm[k])[:200]!r})")
        else:
            problems.append(f"metadata {k}: changed ({str(bm[k])[:120]!r} -> {str(dm[k])[:120]!r})")
    tmpl = dm.get("tokenizer.chat_template", "")
    hits = sorted({p for p in SUSPICIOUS if re.search(p, tmpl, re.I)} -
                  {p for p in SUSPICIOUS if re.search(p, bm.get("tokenizer.chat_template", ""), re.I)})
    if hits:
        problems.append(f"chat template: patterns not in the base's: {hits}")
    same_template = tmpl == bm.get("tokenizer.chat_template", "")
    notes.append("chat template: byte-identical to the base's" if same_template else
                 "chat template: DIFFERS from the base's")

    # ---- layout
    bmap = {t["name"]: t for t in bt}
    dmap = {t["name"]: t for t in dt}
    if set(bmap) != set(dmap):
        problems.append(f"tensors: only in base {sorted(set(bmap) - set(dmap))[:10]}, "
                        f"only in derived {sorted(set(dmap) - set(bmap))[:10]}")
    for n in sorted(set(bmap) & set(dmap)):
        if (bmap[n]["shape"], bmap[n]["type"]) != (dmap[n]["shape"], dmap[n]["type"]):
            problems.append(f"tensor {n}: shape/type {bmap[n]['shape']}/{bmap[n]['type']} -> "
                            f"{dmap[n]['shape']}/{dmap[n]['type']}")

    # ---- bytes, resumable
    state_path = a.derived + ".audit-state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    names = sorted(set(bmap) & set(dmap))
    with open(a.base, "rb") as fb, open(a.derived, "rb") as fd:
        for n in names:
            if n in state:
                continue
            if a.budget and time.time() - t0 > a.budget:
                break
            b, d = bmap[n], dmap[n]
            same = b["len"] == d["len"] and hash_range(fb, b["start"], b["len"]) == hash_range(fd, d["start"], d["len"])
            state[n] = same
    json.dump(state, open(state_path, "w"))
    done = sum(1 for n in names if n in state)
    if done < len(names):
        print(f"hashed {done} of {len(names)} tensors; run again to go on")
        return 2

    last = max(int(m.group(1)) for n in names if (m := re.match(r"blk\.(\d+)\.", n)))
    changed = [n for n in names if not state[n]]
    by_layer = {}
    for n in changed:
        m = re.match(r"blk\.(\d+)\.", n)
        layer = int(m.group(1)) if m else None
        by_layer.setdefault(layer, []).append(n)
        if layer is not None and lo <= layer <= hi:
            continue
        if layer == last and a.allow_mtp:
            continue
        problems.append(f"tensor {n}: bytes differ outside the claimed layers")
    summary = {str(k): len(v) for k, v in sorted(by_layer.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))}
    kinds = sorted({re.sub(r"^blk\.\d+\.", "", n) for n in changed})
    result = {"base": a.base, "derived": a.derived, "pass": not problems, "problems": problems, "notes": notes,
              "tensors": len(names), "changed": len(changed), "changed_by_layer": summary, "changed_kinds": kinds}
    json.dump(result, open(a.derived + ".audit.json", "w"), indent=1)
    ok = a.derived + ".audit-ok"
    if not problems:
        open(ok, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + " audited against " + os.path.basename(a.base) + "\n")
    elif os.path.exists(ok):
        os.replace(ok, ok + ".revoked")
    print(json.dumps(result, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
