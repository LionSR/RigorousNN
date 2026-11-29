"""Calibrate two signed value measurements per shared KV group in native Qwen3 layer zero."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

METHODS = ("raw4", "hybrid2plus2", "raw2", "cache2")


def tensor(directory, name, part, ntokens, heads):
    path = directory / (name + "." + part)
    data = np.memmap(path, dtype="<f4", mode="r")
    if data.size != ntokens * heads * 128:
        raise ValueError(path)
    return data.reshape(ntokens, heads, 128)


def coefficients(directory, doc):
    name = doc["key"]
    n = doc["prefix"]
    nq = doc["queries"]
    total = n + nq
    q = tensor(directory, name, "Qcur-0", total, 16)
    k = tensor(directory, name, "Kcur-0", total, 8)
    result = np.empty((8, 2, nq, n), dtype=np.float64)
    for g in range(8):
        qtail = q[n:, 2 * g : 2 * g + 2, :].transpose(1, 0, 2).astype(np.float64)
        scores = (qtail @ k[:, g].astype(np.float64).T) / np.sqrt(128)
        # Preserve the native, ordinary causal full-context denominator, then retain only the prefix contribution.
        scores[:, :, n:] = np.where(np.tri(nq, dtype=bool)[None, :, :], scores[:, :, n:], -np.inf)
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        result[g] = weights[:, :, :n]
    return result


def select_two(w, basis):
    residual = w - (w @ basis.T) @ basis
    remaining = 1.0 - np.einsum("ij,ij->j", basis, basis)
    chosen = []
    units = []
    for _ in range(2):
        usable = remaining > 1e-10
        score = np.divide(residual**2, remaining, out=np.full_like(w, -np.inf), where=usable)
        i = int(score.argmax())
        chosen.append(i)
        direction = -(basis[:, i] @ basis)
        direction[i] += 1
        for u in units:
            direction -= u[i] * u
        unit = direction / np.linalg.norm(direction)
        residual -= np.dot(w, unit) * unit
        remaining -= unit**2
        remaining[i] = 0.0
        units.append(unit)
    if len(set(chosen)) != 2:
        raise AssertionError("repeated address")
    return np.array(chosen, dtype=int)


def eval_story(doc, native, rows, trained, output_projection, delta_dir=None):
    n = doc["prefix"]
    nq = doc["queries"]
    vals = tensor(native, doc["key"], "Vcur-0", n + nq, 8)[:n]
    exact = np.empty((nq, 16, 128))
    predictions = {m: np.empty_like(exact) for m in METHODS}
    row_errors = {m: [] for m in METHODS}
    reads = {m: [] for m in METHODS}
    masses = rows.sum(axis=-1).ravel()
    dochead = []
    for group in range(8):
        raw_values = np.ascontiguousarray(vals[:, group])
        # Two binary32 prefix vectors, computed once, shared by both query heads in this KV group.
        measurement = trained[group]["measurement"]
        cached = (measurement @ raw_values).astype(np.float64)
        B = measurement.astype(np.float64)
        basis = trained[group]["orthogonal"]
        gram = B @ B.T
        wmat = rows[group].reshape(-1, n)
        target = (wmat @ raw_values.astype(np.float64)).reshape(2, nq, 128)
        exact[:, group * 2 : group * 2 + 2] = target.transpose(1, 0, 2)
        raw_lists = {m: [[] for _ in range(nq)] for m in METHODS}
        for j, w in enumerate(wmat):
            head, jq = divmod(j, nq)
            col = group * 2 + head
            norm = np.linalg.norm(w)
            addresses = np.argsort(-np.abs(w), kind="stable")[:4]
            for method, s in [("raw4", addresses), ("raw2", addresses[:2])]:
                approx = w[s] @ raw_values[s].astype(np.float64)
                coeff_error = np.sqrt(max(0.0, norm**2 - (w[s] @ w[s]))) / norm
                predictions[method][jq, col] = approx
                row_errors[method].append(coeff_error)
                raw_lists[method][jq].extend(s)
            for method, s in [
                ("hybrid2plus2", select_two(w, basis)),
                ("cache2", np.array([], dtype=int)),
            ]:
                rank = len(s)
                gram_all = np.block([[gram, B[:, s]], [B[:, s].T, np.eye(rank)]])
                rhs = np.concatenate([B @ w, w[s]])
                alpha = np.linalg.solve(gram_all, rhs)
                estimate = alpha[:2] @ cached
                if rank:
                    estimate += alpha[2:] @ raw_values[s].astype(np.float64)
                coeff = alpha[:2] @ B
                coeff[s] += alpha[2:]
                if group == 0 and j == 0:
                    design = np.concatenate([B, np.zeros((rank, n))])
                    if rank:
                        design[2 + np.arange(rank), s] = 1.0
                    direct = np.linalg.lstsq(design.T, w, rcond=None)[0]
                    np.testing.assert_allclose(direct @ design, coeff, rtol=2e-6, atol=3e-9)
                    np.testing.assert_allclose(
                        estimate, coeff @ raw_values.astype(np.float64), rtol=3e-5, atol=3e-7
                    )
                predictions[method][jq, col] = estimate
                row_errors[method].append(np.linalg.norm(w - coeff) / norm)
                raw_lists[method][jq].extend(s)
        for method in METHODS:
            cached_count = 2 if method in ("hybrid2plus2", "cache2") else 0
            reads[method].extend(cached_count + len(set(indices)) for indices in raw_lists[method])
    projected = exact.reshape(nq, -1) @ output_projection.T
    out = {}
    for method, pred in predictions.items():
        diff = pred - exact
        if delta_dir is not None and method in ("raw4", "hybrid2plus2"):
            delta_dir.mkdir(parents=True, exist_ok=True)
            diff.astype("<f4").tofile(delta_dir / (doc["key"] + "." + method + ".delta.f32"))
        pdiff = diff.reshape(nq, -1) @ output_projection.T
        out[method] = dict(
            mean_relative_coefficient_error=float(np.mean(row_errors[method])),
            mean_unique_value_vectors_per_group_query=float(np.mean(reads[method])),
            squared_head_error=float(np.square(diff).sum()),
            squared_head_target=float(np.square(exact).sum()),
            squared_output_error=float(np.square(pdiff).sum()),
            squared_output_target=float(np.square(projected).sum()),
        )
        for h in range(16):
            den = np.square(exact[:, h]).sum()
            err = np.square(diff[:, h]).sum()
            dochead.append((doc["key"], method, h, float(err), float(den)))
    return (
        dict(
            key=doc["key"],
            book=doc["book"],
            mean_prefix_attention_mass=float(masses.mean()),
            methods=out,
        ),
        dochead,
    )


def fit_pca(native, cal):
    training = [coefficients(native, d) for d in cal]
    trained = []
    for g in range(8):
        matrix = np.concatenate([r[g].reshape(-1, cal[0]["prefix"]) for r in training])
        # Uncentered SVD. The 128 calibration rows come from 8 stories × 2 heads × 8 continuations.
        eigen, svec = np.linalg.eigh(matrix @ matrix.T)
        rowbasis = (svec[:, -2:].T @ matrix) / np.sqrt(eigen[-2:])[:, None]
        measurement = np.asarray(rowbasis[::-1], dtype=np.float32, order="C")
        orthogonal = np.linalg.qr(measurement.T.astype(np.float64), mode="reduced")[0].T
        trained.append(dict(measurement=measurement, orthogonal=orthogonal))
    return trained


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("panel", "native", "model", "output", "head_csv"):
        p.add_argument("--" + path.replace("_", "-"), dest=path, required=True, type=Path)
    p.add_argument("--delta-dir", type=Path)
    args = p.parse_args()
    docs = json.loads((args.panel / "manifest.json").read_text())
    if len({d["key"] for d in docs}) != len(docs):
        raise ValueError("duplicate story")
    cal = [d for d in docs if d["split"] == "calibration"]
    test = [d for d in docs if d["split"] == "evaluation"]
    if len(cal) != 8 or len(test) != 8:
        raise ValueError("incomplete matched book panel")
    trained = fit_pca(args.native, cal)
    output_tensor = next(
        t for t in GGUFReader(args.model).tensors if t.name == "blk.0.attn_output.weight"
    )
    out_weight = dequantize(output_tensor.data, output_tensor.tensor_type).astype(np.float64)
    stories = []
    headrows = []
    first_by_book = {}
    for doc in test:
        first_by_book.setdefault(doc["book"], doc["key"])
    for d in test:
        summary, heads = eval_story(
            d,
            args.native,
            coefficients(args.native, d),
            trained,
            out_weight,
            args.delta_dir if d["key"] in first_by_book.values() else None,
        )
        stories.append(summary)
        headrows.extend(heads)
    final = {}
    for method in METHODS:
        v = [d["methods"][method] for d in stories]
        final[method] = {
            key: float(np.mean([x[key] for x in v]))
            for key in ("mean_relative_coefficient_error", "mean_unique_value_vectors_per_group_query")
        }
        for space in ("head", "output"):
            err = sum(x[f"squared_{space}_error"] for x in v)
            ref = sum(x[f"squared_{space}_target"] for x in v)
            final[method][space + "_relative_rmse"] = float(np.sqrt(err / ref))

    def wins(metric):
        return sum(d["methods"]["hybrid2plus2"][metric] < d["methods"]["raw4"][metric] for d in stories)

    with args.head_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("story", "method", "head", "squared_error", "squared_target"))
        writer.writerows(headrows)
    result = dict(
        calibration_stories=8,
        heldout_stories=8,
        prefix_tokens=4096,
        continuation_positions=8,
        query_heads=16,
        shared_kv_groups=8,
        head_width=128,
        heldout_rows=8 * 8 * 16,
        mean_prefix_mass=mean(x["mean_prefix_attention_mass"] for x in stories),
        methods=final,
        hybrid_wins_over_raw4_by_story={
            metric: wins(metric)
            for metric in (
                "mean_relative_coefficient_error",
                "squared_head_error",
                "squared_output_error",
            )
        },
        stories=stories,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "stories"}, indent=2))


if __name__ == "__main__":
    main()
