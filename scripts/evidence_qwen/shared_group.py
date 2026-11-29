"""Compare read policies at exactly the same number of distinct native GQA value vectors."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from qwen_hybrid import coefficients, fit_pca, select_two, tensor

METHODS = (
    "raw_joint",
    "raw_joint_relative",
    "pca_shared_union",
    "pca_shared_greedy",
    "half_shared_group",
    "half_per_head",
)


def pooled_greedy(w, b, count):
    residual = w - (w @ b.T) @ b
    left = 1.0 - np.sum(b * b, axis=0)
    chosen = []
    units = []
    for _ in range(count):
        scores = np.divide(
            np.square(residual).sum(axis=0), left, out=np.full(left.shape, -np.inf), where=left > 1e-10
        )
        index = int(scores.argmax())
        chosen.append(index)
        u = -(b[:, index] @ b)
        u[index] += 1.0
        for prev in units:
            u -= prev[index] * prev
        u /= np.linalg.norm(u)
        residual -= (w @ u)[:, None] * u[None, :]
        left -= u * u
        left[index] = 0.0
        units.append(u)
    return np.array(chosen)


def hybrid(w, b, gram, indices, cache, v):
    n = len(indices)
    gram_all = np.block([[gram, b[:, indices]], [b[:, indices].T, np.eye(n)]])
    alpha = np.linalg.solve(gram_all, np.concatenate([b @ w, w[indices]]))
    pred = alpha[:2] @ cache + alpha[2:] @ v[indices].astype(np.float64)
    coeff = alpha[:2] @ b
    coeff[indices] += alpha[2:]
    return pred, coeff


def story(doc, native, trained, output_weight, delta_dir=None):
    n = doc["prefix"]
    nq = doc["queries"]
    rows = coefficients(native, doc)
    v = tensor(native, doc["key"], "Vcur-0", n + nq, 8)[:n]
    half = np.zeros((2, n), dtype=np.float32)
    half[0, : n // 2] = 1 / np.sqrt(n // 2)
    half[1, n // 2 :] = 1 / np.sqrt(n - n // 2)
    half64 = half.astype(np.float64)
    halforth = np.linalg.qr(half64.T, mode="reduced")[0].T
    exact = np.empty((nq, 16, 128))
    pred = {m: np.empty_like(exact) for m in METHODS}
    rel = {m: [] for m in METHODS}
    counts = {m: [] for m in METHODS}
    budgets = Counter()
    for g in range(8):
        values = np.ascontiguousarray(v[:, g])
        b = trained[g]["measurement"]
        b64 = b.astype(np.float64)
        borth = trained[g]["orthogonal"]
        pca_cache = (b @ values).astype(np.float64)
        fixed_cache = (half @ values).astype(np.float64)
        gram = b64 @ b64.T
        hgram = half64 @ half64.T
        all_truth = (rows[g].reshape(-1, n) @ values.astype(np.float64)).reshape(2, nq, 128)
        exact[:, 2 * g : 2 * g + 2] = all_truth.transpose(1, 0, 2)
        for j in range(nq):
            w = rows[g, :, j]
            norm = np.linalg.norm(w, axis=1)
            pca_union = np.unique(np.concatenate([select_two(row, borth) for row in w]))
            budget = 2 + len(pca_union)
            budgets[budget] += 1
            fixed_per = [select_two(row, halforth) for row in w]
            fixed_union = len(np.unique(np.concatenate(fixed_per))) + 2
            fixed_group = pooled_greedy(w, halforth, budget - 2)
            pca_group = pooled_greedy(w, borth, budget - 2)
            top = np.argsort(-np.square(w).sum(axis=0), kind="stable")[:budget]
            scaled = np.argsort(-np.square(w / norm[:, None]).sum(axis=0), kind="stable")[:budget]
            for m in METHODS:
                counts[m].append(fixed_union if m == "half_per_head" else budget)
            for h in range(2):
                for method, indices in [("raw_joint", top), ("raw_joint_relative", scaled)]:
                    pred[method][j, g * 2 + h] = w[h, indices] @ values[indices].astype(np.float64)
                    rel[method].append(
                        np.sqrt(max(0.0, norm[h] ** 2 - np.sum(w[h, indices] ** 2))) / norm[h]
                    )
                for method, bank, dgram, indices, cache in [
                    ("pca_shared_union", b64, gram, pca_union, pca_cache),
                    ("pca_shared_greedy", b64, gram, pca_group, pca_cache),
                    ("half_shared_group", half64, hgram, fixed_group, fixed_cache),
                    ("half_per_head", half64, hgram, fixed_per[h], fixed_cache),
                ]:
                    answer, coef = hybrid(w[h], bank, dgram, indices, cache, values)
                    pred[method][j, g * 2 + h] = answer
                    rel[method].append(np.linalg.norm(w[h] - coef) / norm[h])
    proj = exact.reshape(nq, -1) @ output_weight.T
    ref_h = float(np.square(exact).sum())
    ref_o = float(np.square(proj).sum())
    details = {}
    for method in METHODS:
        d = pred[method] - exact
        names = {
            "raw_joint": "group_raw",
            "pca_shared_union": "group_pca",
            "half_shared_group": "group_halves",
        }
        if delta_dir is not None and method in names:
            delta_dir.mkdir(parents=True, exist_ok=True)
            d.astype("<f4").tofile(delta_dir / (doc["key"] + "." + names[method] + ".delta.f32"))
        details[method] = dict(
            mean_relative_coefficient_error=float(np.mean(rel[method])),
            mean_unique_vectors=float(np.mean(counts[method])),
            squared_head_error=float(np.square(d).sum()),
            squared_output_error=float(np.square(d.reshape(nq, -1) @ output_weight.T).sum()),
        )
    return dict(
        key=doc["key"],
        book=doc["book"],
        budget_histogram=budgets,
        squared_head_target=ref_h,
        squared_output_target=ref_o,
        methods=details,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "native", "model", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--delta-dir", type=Path)
    a = p.parse_args()
    docs = json.loads((a.panel / "manifest.json").read_text())
    cal = [d for d in docs if d["split"] == "calibration"]
    test = [d for d in docs if d["split"] == "evaluation"]
    trained = fit_pca(a.native, cal)
    o = next(t for t in GGUFReader(a.model).tensors if t.name == "blk.0.attn_output.weight")
    weight = dequantize(o.data, o.tensor_type).astype(np.float64)
    first_by_book = {}
    for d in test:
        first_by_book.setdefault(d["book"], d["key"])
    stories = [
        story(d, a.native, trained, weight, a.delta_dir if d["key"] in first_by_book.values() else None)
        for d in test
    ]
    summary = {}
    for m in METHODS:
        rows = [r["methods"][m] for r in stories]
        vals = {
            k: float(np.mean([v[k] for v in rows]))
            for k in ["mean_relative_coefficient_error", "mean_unique_vectors"]
        }
        for x in ["head", "output"]:
            vals[x + "_relative_rmse"] = float(
                np.sqrt(
                    sum(v["squared_" + x + "_error"] for v in rows)
                    / sum(d["squared_" + x + "_target"] for d in stories)
                )
            )
            vals[x + "_stories_better_than_raw_joint"] = sum(
                d["methods"][m]["squared_" + x + "_error"]
                < d["methods"]["raw_joint"]["squared_" + x + "_error"]
                for d in stories
            )
        summary[m] = vals
    hist = sum((Counter(d["budget_histogram"]) for d in stories), Counter())
    a.output.write_text(
        json.dumps(dict(budget_histogram=hist, methods=summary, stories=stories), indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
