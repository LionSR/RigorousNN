"""Capture layer-0 tensors from the pinned native llama.cpp binary, one story at a time."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for field in ("panel", "out", "capture", "runtime", "model"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with a.model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != "ebfd42b196c529c3b692c549585e62cc6e817b5a5aff8375b3724cdfbafa651a":
        raise ValueError("unexpected Qwen3 GGUF digest")
    docs = json.loads((a.panel / "manifest.json").read_text())
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=str(a.runtime.resolve()),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    for d in docs:
        tokenfile = a.panel / (d["key"] + ".i32")
        prefix = a.out / d["key"]
        with (a.out / (d["key"] + ".log")).open("w") as log:
            subprocess.run(
                [
                    str(a.capture.resolve()),
                    str(a.model.resolve()),
                    str(tokenfile.resolve()),
                    str(prefix.resolve()),
                ],
                env=env,
                stdout=log,
                stderr=log,
                check=True,
            )
        if tokenfile.read_bytes() != Path(str(prefix) + ".tokens.i32").read_bytes():
            raise ValueError(d["key"])
        n = d["prefix"] + d["queries"]
        for name, heads in [("Qcur-0", 16), ("Kcur-0", 8), ("Vcur-0", 8)]:
            size = Path(str(prefix) + "." + name).stat().st_size
            if size != n * heads * 128 * 4:
                raise ValueError((d["key"], name, size))
        print(d["split"], d["key"], flush=True)


if __name__ == "__main__":
    main()
