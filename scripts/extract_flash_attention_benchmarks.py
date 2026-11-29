#!/usr/bin/env python3
"""Collect published FlashAttention benchmark numbers into one JSON file.

The numbers are prediction targets for cost models of attention. They are read from the
arXiv sources of the three FlashAttention papers:

* tables of FlashAttention (arXiv:2205.14135), parsed from the LaTeX source;
* bar labels of the speed figures of FlashAttention-2 (arXiv:2307.08691) and
  FlashAttention-3 (arXiv:2407.08608), recovered from the PDF figures by position;
* hardware constants and two small tables quoted in the text, entered by hand below with a
  pointer to the passage they come from.

Usage:
    python3 scripts/extract_flash_attention_benchmarks.py FA1_SRC FA2_SRC FA3_SRC OUT.json

where each *_SRC is the directory of the unpacked arXiv e-print. Requires `pdftotext`.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

HARDWARE = {
    "A100": {
        "streaming_multiprocessors": 108,
        "sram_per_sm_kilobytes": 192,
        "hbm_gigabytes": [40, 80],
        "hbm_bandwidth_terabytes_per_s": [1.5, 2.0],
        "sram_bandwidth_terabytes_per_s_estimate": 19,
        "peak_matmul_tflops": {"fp16": 312, "bf16": 312},
        "peak_non_matmul_tflops": {"fp32": 19.5},
        "source": "arXiv:2205.14135 Section 2.1 (memory); arXiv:2307.08691 Section 3.1 "
                  "(throughput, SM count)",
    },
    "H100": {
        "streaming_multiprocessors": 132,
        "peak_matmul_tflops": {"fp16": 989},
        "clock_megahertz_for_peak": 1830,
        "source": "arXiv:2407.08608 Appendix on system and libraries, and the FP8 "
                  "benchmark description",
    },
}

FLOAT_FORMATS = {
    "fp32": {"bits": 32, "exponent_bits": 8, "fraction_bits": 23},
    "fp16": {"bits": 16, "exponent_bits": 5, "fraction_bits": 10},
    "bf16": {"bits": 16, "exponent_bits": 8, "fraction_bits": 7},
    "note": "IEEE 754 binary32 and binary16, and bfloat16. FP8 has more than one layout; "
            "it is not recorded here because the sources read do not state which is used.",
}

HAND_ENTERED = {
    "fa3_ablation_pipelining": {
        "source": "arXiv:2407.08608, ablation table (2-stage pipelining experiments)",
        "setting": {"gpu": "H100", "format": "fp16", "causal": False, "batch": 4,
                    "seqlen": 8448, "heads": 16, "head_dim": 128, "pass": "forward"},
        "rows": [
            {"configuration": "FlashAttention-3", "time_ms": 3.538, "tflops": 661},
            {"configuration": "no GEMM-softmax pipelining, warp specialization",
             "time_ms": 4.021, "tflops": 582},
            {"configuration": "GEMM-softmax pipelining, no warp specialization",
             "time_ms": 4.105, "tflops": 570},
        ],
    },
    "fa3_numerical_error": {
        "source": "arXiv:2407.08608, numerical error table",
        "setting": "RMSE against an FP64 reference; entries of Q, K, V drawn from "
                   "N(0,1) + N(0,100) * Bernoulli(0.001)",
        "fp16": {"baseline": 3.2e-4, "FlashAttention-2": 1.9e-4, "FlashAttention-3": 1.9e-4},
        "fp8": {"baseline": 2.4e-2, "FlashAttention-3": 9.1e-3,
                "no block quantization": 9.3e-3, "no incoherent processing": 2.4e-2},
    },
    "flops_convention": {
        "source": "arXiv:2307.08691, benchmarking attention",
        "forward": "4 * seqlen^2 * head_dim * heads (per sequence)",
        "causal": "divide by 2",
        "backward": "multiply forward by 2.5",
        "fa2_setting": "sequence length 512 ... 16k, batch size chosen so that the total "
                       "number of tokens is 16k, hidden dimension 2048",
    },
}


def parse_tex_table(path: Path) -> dict:
    text = path.read_text()
    caption = re.search(r"\\caption\{(.*?)\}\s*\n", text, flags=re.S)
    header = None
    rows = {}
    for line in text.splitlines():
        if "&" not in line:
            continue
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        clean = []
        for c in cells:
            c = re.sub(r"\\(textbf|underline)\{", "", c).replace("}", "")
            c = c.replace("\\sysname", "FlashAttention").strip()
            clean.append(c)
        if header is None:
            header = clean[1:]
            continue
        values = []
        for c in clean[1:]:
            values.append(None if c in ("-", "") else float(c))
        rows[clean[0]] = values
    return {
        "caption": re.sub(r"\s+", " ", caption.group(1)).replace("\\sysname", "FlashAttention")
        if caption else "",
        "sequence_lengths": [int(h) for h in header],
        "rows": rows,
    }


def parse_figure(path: Path) -> dict:
    out = subprocess.run(["pdftotext", "-bbox", str(path), "-"], capture_output=True,
                         text=True, check=True).stdout
    words = [(float(a), float(b), float(c), float(d), w) for a, b, c, d, w in re.findall(
        r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>',
        out)]
    layout = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True,
                            text=True, check=True).stdout
    title = next((line.strip() for line in layout.splitlines()
                  if "speed" in line.lower() and "(" in line), "")
    tick_like = [w for w in words if re.fullmatch(r"\d+k?", w[4])]
    y_axis = max(w[1] for w in tick_like)
    ticks = sorted(((w[0] + w[2]) / 2, w[4]) for w in tick_like if abs(w[1] - y_axis) < 2)
    x_axis = min(w[0] for w in words if re.fullmatch(r"\d+", w[4]))
    skip = {"OOM", "Sequence", "length", "Speed", "Attention"}
    legend_x = statistics.mode(round(w[0]) for w in words
                               if re.match(r"[A-Za-z]", w[4]) and w[4] not in skip)
    by_row: dict[float, list] = {}
    for w in words:
        if (re.match(r"[A-Za-z]", w[4]) and w[1] < y_axis - 20 and w[4] != "OOM"
                and w[0] >= legend_x - 1):
            by_row.setdefault(round(w[1]), []).append(w)
    legend = [" ".join(x[4] for x in sorted(row, key=lambda x: x[0]))
              for _, row in sorted(by_row.items()) if min(x[0] for x in row) < legend_x + 1.5]
    bars = [w for w in words
            if (re.fullmatch(r"\d+(\.\d+)?", w[4]) or w[4] == "OOM")
            and w[1] < y_axis - 5 and w[0] > x_axis + 20]
    centers = sorted((w[0] + w[2]) / 2 for w in bars)
    pitch = statistics.median(b - a for a, b in zip(centers, centers[1:]) if 4 < b - a < 20)
    count = len(legend)
    placed = []
    for w in bars:
        cx = (w[0] + w[2]) / 2
        tick_x, tick_label = min(ticks, key=lambda t: abs(t[0] - cx))
        placed.append(((cx - tick_x) / pitch, tick_label, w[4]))
    # The group of bars is either centred on its tick label or starts at it.
    cells: dict[tuple[str, str], float | None] | None = None
    for shift in ((count - 1) / 2, 0.0):
        trial: dict[tuple[str, str], float | None] = {}
        ok = True
        for offset, tick_label, label in placed:
            k = round(offset + shift)
            key = (tick_label, legend[k]) if 0 <= k < count else None
            if key is None or key in trial:
                ok = False
                break
            trial[key] = None if label == "OOM" else float(label)
        if ok:
            cells = trial
            break
    if cells is None:
        raise ValueError(f"{path.name}: cannot place the bar labels")
    labels = [label for _, label in ticks]
    return {
        "title": title,
        "sequence_lengths": labels,
        "tflops": {m: [cells.get((label, m)) for label in labels] for m in legend},
    }


def figure_setting(name: str) -> dict:
    m = re.search(r"causal_(True|False)_hdim_(\d+)_(fwd_bwd|fwd|bwd)_speed", name)
    return {
        "gpu": "H100" if "h100" in name else "A100",
        "format": "fp8" if "fp8" in name else "fp16",
        "causal": m.group(1) == "True",
        "head_dim": int(m.group(2)),
        "pass": {"fwd": "forward", "bwd": "backward", "fwd_bwd": "forward+backward"}[m.group(3)],
    }


def main() -> None:
    fa1, fa2, fa3, out = (Path(p) for p in sys.argv[1:5])
    data = {
        "description": "Published FlashAttention benchmark numbers, collected as prediction "
                       "targets. Figure values are bar labels (TFLOPs/s; null means the "
                       "figure shows OOM or no bar).",
        "hardware": HARDWARE,
        "float_formats": FLOAT_FORMATS,
        "hand_entered": HAND_ENTERED,
        "fa1_tables": {
            "source": "arXiv:2205.14135, appendix tables; one A100 with 40 GB, with dropout "
                      "and a padding mask",
        },
        "figures": [],
    }
    for table in sorted((fa1 / "tables").glob("*.tex")):
        if table.stem in ("long_documents", "pathx"):
            continue  # accuracy tables, not runtime or memory
        try:
            data["fa1_tables"][table.stem] = parse_tex_table(table)
        except (ValueError, AttributeError, TypeError) as err:
            print(f"skipped {table.name}: {err}", file=sys.stderr)
    for paper, root in (("arXiv:2307.08691", fa2), ("arXiv:2407.08608", fa3)):
        for fig in sorted((root / "figs").glob("*_speed.pdf")):
            try:
                entry = parse_figure(fig)
            except (ValueError, statistics.StatisticsError) as err:
                print(f"skipped {fig.name}: {err}", file=sys.stderr)
                continue
            entry.update(figure_setting(fig.name))
            entry["source"] = f"{paper}, figure file {fig.name}"
            data["figures"].append(entry)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(data['figures'])} figures, "
          f"{len(data['fa1_tables']) - 1} tables")


if __name__ == "__main__":
    main()
