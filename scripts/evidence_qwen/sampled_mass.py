"""Estimate omitted prefix mass with uniformly sampled unseen keys at fixed oracle-selected value addresses.

Place beside qwen_hybrid.py or add that script's directory to PYTHONPATH. The deployed
estimator receives only selected, sampled and currently visible suffix logits. Offline
dense rows determine the frozen published supports and evaluation targets.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from qwen_hybrid import coefficients, fit_pca, select_two, tensor

SIZES = (8, 32, 128)
SEEDS = (107, 211, 307, 401, 503, 601, 701, 809)
METHODS = ("sparse", "oracle_uniform") + tuple(f"sample_{m}" for m in SIZES)


def estimate(selected, suffix, sampled, population):
    """Inputs are unnormalized dot-product logits, with no hidden row normalizer."""
    shift = np.maximum(selected.max(axis=1), suffix.max(axis=1))
    if sampled.shape[1]:
        shift = np.maximum(shift, sampled.max(axis=1))
    shift = shift[:, None]
    selected_numerator = np.exp(selected - shift)
    suffix_numerator = np.exp(suffix - shift).sum(axis=1, keepdims=True)
    omitted = np.zeros_like(suffix_numerator)
    if sampled.shape[1]:
        omitted = population * np.exp(sampled - shift).mean(axis=1, keepdims=True)
    denominator = (
        selected_numerator.sum(axis=1, keepdims=True) + suffix_numerator + omitted
    )
    weights = (selected_numerator + omitted / selected.shape[1]) / denominator
    return weights, weights.sum(axis=1)


def run_story(data, index, native, banks, wo, delta_dir=None):
    n, nq = data["prefix"], data["queries"]
    width, groups = 128, 8
    true_rows = coefficients(native, data)
    q = tensor(native, data["key"], "Qcur-0", n + nq, 16)[n:]
    k = tensor(native, data["key"], "Kcur-0", n + nq, groups)
    v = tensor(native, data["key"], "Vcur-0", n + nq, groups)[:n]
    shape = (nq, 2 * groups, width)
    exact = np.zeros(shape)
    predictions = {m: np.zeros((len(SEEDS), *shape)) for m in METHODS}
    masses = {m: np.zeros((len(SEEDS), *shape[:2])) for m in METHODS}
    selections, true_mass = [], np.zeros(shape[:2])
    for g in range(groups):
        heads = slice(2 * g, 2 * g + 2)
        ref = true_rows[g]
        basis = banks[g]["orthogonal"]
        values = v[:, g].astype(np.float64)
        exact[:, heads] = (
            (ref.reshape(-1, n) @ values).reshape(2, nq, width).transpose(1, 0, 2)
        )
        true_mass[:, heads] = ref.sum(axis=2).T
        # One random ordering for both grouped heads and all query positions/budgets.
        priorities = [
            np.random.default_rng(np.random.SeedSequence([seed, index, g])).permutation(
                n
            )
            for seed in SEEDS
        ]
        for t in range(nq):
            row = ref[:, t]
            c = 2 + len(np.unique(np.concatenate([select_two(w, basis) for w in row])))
            support = np.argsort(-np.square(row).sum(axis=0), kind="stable")[:c]
            selections.append(c)
            selected_values = values[support]
            visible = q[t, heads].astype(np.float64) / np.sqrt(width)
            z_selected = visible @ k[support, g].astype(np.float64).T
            z_suffix = visible @ k[n : n + t + 1, g].astype(np.float64).T
            z_empty = np.empty((2, 0))
            sparse, mass = estimate(z_selected, z_suffix, z_empty, 0)
            predictions["sparse"][:, t, heads] = sparse @ selected_values
            masses["sparse"][:, t, heads] = mass
            raw = row[:, support]
            oracle = raw + (row.sum(axis=1) - raw.sum(axis=1))[:, None] / c
            predictions["oracle_uniform"][:, t, heads] = oracle @ selected_values
            masses["oracle_uniform"][:, t, heads] = oracle.sum(axis=1)
            np.testing.assert_allclose(
                sparse,
                raw
                / (1 - row.sum(axis=1, keepdims=True) + raw.sum(axis=1, keepdims=True)),
                rtol=2e-11,
                atol=2e-12,
            )
            unseen = np.ones(n, dtype=bool)
            unseen[support] = False
            if t == 0:
                # Offline unit check: observing every omitted key gives the published oracle coefficients.
                full_omit = visible @ k[:n, g][unseen].astype(np.float64).T
                full, _ = estimate(z_selected, z_suffix, full_omit, n - c)
                np.testing.assert_allclose(full, oracle, rtol=2e-11, atol=2e-12)
            for replicate, priority in enumerate(priorities):
                addresses = priority[unseen[priority]][: max(SIZES)]
                sampled = visible @ k[addresses, g].astype(np.float64).T
                for m in SIZES:
                    weights, mass = estimate(
                        z_selected, z_suffix, sampled[:, :m], n - c
                    )
                    name = f"sample_{m}"
                    predictions[name][replicate, t, heads] = weights @ selected_values
                    masses[name][replicate, t, heads] = mass
    target_projected = exact.reshape(nq, -1) @ wo.T
    result = {}
    for name in METHODS:
        delta = predictions[name] - exact
        if delta_dir is not None and name in ("sample_32", "sample_128"):
            delta_dir.mkdir(parents=True, exist_ok=True)
            np.asarray(delta[0], dtype="<f4").tofile(
                delta_dir / f"{data['key']}.{name}.delta.f32"
            )
        projected = delta.reshape(len(SEEDS) * nq, -1) @ wo.T
        projected = projected.reshape(len(SEEDS), nq, -1)
        error = masses[name] - true_mass
        result[name] = dict(
            head_se=np.sum(delta**2, axis=(1, 2, 3)).tolist(),
            output_se=np.sum(projected**2, axis=(1, 2)).tolist(),
            prefix_mass_bias=error.mean(axis=(1, 2)).tolist(),
            prefix_mass_mae=np.abs(error).mean(axis=(1, 2)).tolist(),
            prefix_mass_mse=(error**2).mean(axis=(1, 2)).tolist(),
        )
    return dict(
        key=data["key"],
        book=data["book"],
        prefix=n,
        queries=nq,
        mean_selected_vectors=float(np.mean(selections)),
        mean_actual_prefix_mass=float(true_mass.mean()),
        head_target=float(np.sum(exact**2)),
        output_target=float(np.sum(target_projected**2)),
        methods=result,
    )


def summarize(stories):
    table = {}
    for method in METHODS:
        rows = [s["methods"][method] for s in stories]
        entry = {}
        for space in ("head", "output"):
            se = np.array([r[space + "_se"] for r in rows]).sum(axis=0)
            norm = sum(s[space + "_target"] for s in stories)
            entry[space + "_relative_rmse"] = np.sqrt(se.mean() / norm)
            entry[space + "_seed_range"] = [
                np.sqrt(se.min() / norm),
                np.sqrt(se.max() / norm),
            ]
        for k in ("prefix_mass_bias", "prefix_mass_mae", "prefix_mass_mse"):
            entry[k] = np.mean([r[k] for r in rows])
        entry["prefix_mass_rmse"] = np.sqrt(entry.pop("prefix_mass_mse"))
        table[method] = entry
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("panel", "native", "model", "output"):
        ap.add_argument("--" + field, type=Path, required=True)
    ap.add_argument(
        "--reference-mass",
        type=Path,
        help="Optional numerical reproduction check of the two published controls.",
    )
    ap.add_argument(
        "--delta-dir",
        type=Path,
        help="Export seed 107 sample_32 and sample_128 head deltas for the first evaluation story per book.",
    )
    args = ap.parse_args()
    ds = json.loads((args.panel / "manifest.json").read_text())
    train = [d for d in ds if d["split"] == "calibration"]
    test = [d for d in ds if d["split"] == "evaluation"]
    assert len(train) == len(test) == 8
    banks = fit_pca(args.native, train)
    tensor_o = next(
        t
        for t in GGUFReader(args.model).tensors
        if t.name == "blk.0.attn_output.weight"
    )
    wo = dequantize(tensor_o.data, tensor_o.tensor_type).astype(np.float64)
    first = {}
    for doc in test:
        first.setdefault(doc["book"], doc["key"])
    stories = [
        run_story(
            d,
            i,
            args.native,
            banks,
            wo,
            args.delta_dir if d["key"] in first.values() else None,
        )
        for i, d in enumerate(test)
    ]
    table = summarize(stories)
    if args.reference_mass:
        previous = {
            s["key"]: s for s in json.loads(args.reference_mass.read_text())["stories"]
        }
        for story in stories:
            other = previous[story["key"]]
            assert other["mean_unique_vectors"] == story["mean_selected_vectors"]
            for m, old in [
                ("sparse", "raw_sparse_softmax"),
                ("oracle_uniform", "raw_uniform_residual"),
            ]:
                for space in ("head", "output"):
                    np.testing.assert_allclose(
                        story["methods"][m][space + "_se"],
                        other["methods"][old]["squared_" + space + "_error"],
                        rtol=2e-11,
                    )
    per_story = {s["key"]: summarize([s]) for s in stories}
    rankings = {
        name: {
            space: sorted(rows, key=lambda m: rows[m][space + "_relative_rmse"])
            for space in ("head", "output")
        }
        for name, rows in per_story.items()
    }
    out = dict(
        seeds=SEEDS,
        sample_sizes=SIZES,
        calibration_stories=len(train),
        held_out_stories=len(test),
        held_out_head_rows=sum(s["queries"] * 16 for s in stories),
        mean_selected_vectors=np.mean([s["mean_selected_vectors"] for s in stories]),
        mean_actual_prefix_mass=np.mean(
            [s["mean_actual_prefix_mass"] for s in stories]
        ),
        pooled=table,
        per_story=per_story,
        story_rankings=rankings,
        raw=stories,
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
