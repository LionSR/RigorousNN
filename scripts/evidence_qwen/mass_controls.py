"""Test raw-only decoders that preserve pooled mass at exactly the matched GQA vector count."""

import argparse
import json
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from qwen_hybrid import coefficients, fit_pca, select_two, tensor

METHODS = ("raw_joint", "raw_mass_rescale", "raw_uniform_residual", "raw_sparse_softmax")


def run_story(d, native, banks, wo, delta_dir=None):
    n = d["prefix"]
    nq = d["queries"]
    rows = coefficients(native, d)
    values = tensor(native, d["key"], "Vcur-0", n + nq, 8)[:n]
    truth = np.empty((nq, 16, 128))
    out = {m: np.zeros_like(truth) for m in METHODS}
    errors = {m: [] for m in METHODS}
    nreads = []
    for g in range(8):
        v = values[:, g].astype(np.float64)
        w_all = rows[g]
        truth[:, 2 * g : 2 * g + 2] = (w_all.reshape(-1, n) @ v).reshape(2, nq, 128).transpose(1, 0, 2)
        for t in range(nq):
            w = w_all[:, t]
            basis = banks[g]["orthogonal"]
            c = 2 + len(np.unique(np.concatenate([select_two(u, basis) for u in w])))
            nreads.append(c)
            s = np.argsort(-np.square(w).sum(axis=0), kind="stable")[:c]
            for h, row in enumerate(w):
                picked = row[s]
                s_mass = picked.sum()
                mass = row.sum()
                if not 0 < s_mass <= mass + 1e-12:
                    raise ValueError("invalid prefix masses")
                scores = {
                    "raw_joint": picked,
                    "raw_mass_rescale": picked * (mass / s_mass),
                    "raw_uniform_residual": picked + (mass - s_mass) / c,
                    "raw_sparse_softmax": picked / (s_mass + 1.0 - mass),
                }
                for m, coef in scores.items():
                    if m in ("raw_mass_rescale", "raw_uniform_residual"):
                        np.testing.assert_allclose(coef.sum(), mass, rtol=1e-10, atol=1e-12)
                    out[m][t, 2 * g + h] = coef @ v[s]
                    row_delta = row.copy()
                    row_delta[s] -= coef
                    errors[m].append(float(np.linalg.norm(row_delta) / np.linalg.norm(row)))
    projected = truth.reshape(nq, -1) @ wo.T
    result = {}
    for m, pred in out.items():
        e = pred - truth
        if delta_dir is not None and m != "raw_joint":
            delta_dir.mkdir(parents=True, exist_ok=True)
            e.astype("<f4").tofile(delta_dir / (d["key"] + "." + m + ".delta.f32"))
        result[m] = dict(
            mean_relative_coefficient_error=float(np.mean(errors[m])),
            squared_head_error=float(np.square(e).sum()),
            squared_output_error=float(np.square(e.reshape(nq, -1) @ wo.T).sum()),
        )
    return dict(
        key=d["key"],
        book=d["book"],
        mean_unique_vectors=float(np.mean(nreads)),
        squared_head_target=float(np.square(truth).sum()),
        squared_output_target=float(np.square(projected).sum()),
        methods=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "native", "model", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--delta-dir", type=Path)
    a = p.parse_args()
    ds = json.loads((a.panel / "manifest.json").read_text())
    banks = fit_pca(a.native, [d for d in ds if d["split"] == "calibration"])
    o = next(t for t in GGUFReader(a.model).tensors if t.name == "blk.0.attn_output.weight")
    wo = dequantize(o.data, o.tensor_type).astype(np.float64)
    test = [d for d in ds if d["split"] == "evaluation"]
    first_by_book = {}
    for d in test:
        first_by_book.setdefault(d["book"], d["key"])
    reports = [
        run_story(d, a.native, banks, wo, a.delta_dir if d["key"] in first_by_book.values() else None)
        for d in test
    ]
    summary = {}
    for m in METHODS:
        summary[m] = {
            "mean_relative_coefficient_error": float(
                np.mean([d["methods"][m]["mean_relative_coefficient_error"] for d in reports])
            )
        }
        for space in ("head", "output"):
            numerator = sum(d["methods"][m]["squared_" + space + "_error"] for d in reports)
            denominator = sum(d["squared_" + space + "_target"] for d in reports)
            summary[m][space + "_relative_rmse"] = float(np.sqrt(numerator / denominator))
    a.output.write_text(json.dumps(dict(methods=summary, stories=reports), indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
