#!/usr/bin/env python3
"""Compare the communication-versus-computation model with published throughput.

The model is the one of `RigorousNN/NN/AttentionCost.lean`: with memory bandwidth `B`
(bytes/s), peak matrix-product rate `R` (FLOPs/s) and `b` bytes per stored element,

* standard attention:   communication / computation = b * R / (d * B)
* blocked pass (Flash): communication / computation = b * R / (2 * Br * B)

where `d` is the head dimension and `Br` the number of rows of a query block. Two ways of
turning the ratio `r` into a throughput are reported: `R / (1 + r)` if communication and
computation do not overlap, and `R / max(1, r)` if they overlap completely.

Usage: python3 scripts/compare_attention_cost_model.py [targets.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "benchmarks/flash_attention/targets.json"
# Query-block rows of the forward kernel without dropout on a compute-capability 8.0 device,
# read from csrc/flash_attn/src/flash_fwd_launch_template.h of Dao-AILab/flash-attention.
QUERY_BLOCK_ROWS = {64: 128, 128: 128}
BYTES_PER_ELEMENT = 2  # fp16 / bf16


def main() -> None:
    data = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT).read_text())
    a100 = data["hardware"]["A100"]
    rate = a100["peak_matmul_tflops"]["fp16"]
    bandwidths = a100["hbm_bandwidth_terabytes_per_s"]
    print(f"A100: peak matrix-product rate {rate} TFLOPs/s, memory bandwidth "
          f"{bandwidths[0]}-{bandwidths[1]} TB/s, {BYTES_PER_ELEMENT} bytes per element\n")
    for head_dim, rows in QUERY_BLOCK_ROWS.items():
        fig = next(f for f in data["figures"]
                   if f["gpu"] == "A100" and not f["causal"] and f["head_dim"] == head_dim
                   and f["pass"] == "forward")
        print(f"forward pass, no causal mask, head dimension {head_dim} "
              f"(sequence lengths {', '.join(fig['sequence_lengths'])})")
        for method, key, ratio_of in (
            ("standard attention", "Pytorch", lambda b: BYTES_PER_ELEMENT * rate / (head_dim * b)),
            (f"blocked pass, Br = {rows}", "FlashAttention-2",
             lambda b: BYTES_PER_ELEMENT * rate / (2 * rows * b)),
        ):
            ratios = [ratio_of(b) for b in bandwidths]
            no_overlap = sorted(rate / (1 + r) for r in ratios)
            overlap = sorted(rate / max(1.0, r) for r in ratios)
            measured = [v for v in fig["tflops"][key] if v is not None]
            print(f"  {method}")
            print(f"    communication / computation : {min(ratios):.2f} - {max(ratios):.2f}")
            print(f"    predicted, no overlap       : {no_overlap[0]:.0f} - {no_overlap[1]:.0f} TFLOPs/s")
            print(f"    predicted, full overlap     : {overlap[0]:.0f} - {overlap[1]:.0f} TFLOPs/s")
            print(f"    measured ({key})".ljust(32) + f": {min(measured):.0f} - {max(measured):.0f} TFLOPs/s")
            implied = [rate / m - 1 for m in (max(measured), min(measured))]
            print(f"    overhead implied by measurement (time / matmul time - 1): "
                  f"{implied[0]:.2f} - {implied[1]:.2f}")
        print()


if __name__ == "__main__":
    main()
