"""Reconstruct the native fused first-layer causal head from captured Q, K and V."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument(
        "--f32-kv", action="store_true", help="check the trace-f32 kernel"
    )
    args = parser.parse_args()

    def tensor(name, heads):
        return np.fromfile(str(args.prefix) + "." + name + "-0", dtype="<f4").reshape(
            -1, heads, 128
        )

    q = tensor("Qcur", 16)
    k = tensor("Kcur", 8)
    v = tensor("Vcur", 8)
    if not args.f32_kv:
        k = k.astype(np.float16).astype(np.float32)
        v = v.astype(np.float16).astype(np.float32)
    native = tensor("kqv_out", 16)
    positions = sorted(set([0, 1, len(q) // 2, *range(max(0, len(q) - 8), len(q))]))
    err, reference, maximum = 0.0, 0.0, 0.0
    for pos in positions:
        for h in range(16):
            score = (k[: pos + 1, h // 2] @ q[pos, h]) / np.float32(np.sqrt(128))
            p = np.exp(score - score.max())
            p /= p.sum()
            answer = p @ v[: pos + 1, h // 2]
            residual = answer - native[pos, h]
            maximum = max(maximum, float(np.abs(residual).max()))
            err += float(residual @ residual)
            reference += float(native[pos, h] @ native[pos, h])
    print(
        json.dumps(
            dict(
                tokens=len(q),
                heads=16,
                positions=positions,
                max_absolute_error=maximum,
                relative_rmse=(err / reference) ** 0.5,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
