"""Measure worst-case value-read error on frozen learned causal attention rows.

Run with OPENBLAS_NUM_THREADS=1. Supply a clean checkout of
https://github.com/batuhne/transformer-from-scratch at the revision below.
The checkpoint is a 32-character-context teaching model. Its score computation
is unchanged; the experiment measures scalar value approximation only.
"""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REVISION = "d72624da3b5f858c59a7dc688d0550dbd0de660e"
CHECKPOINT_HASH = "b08154344eb69df2b743ddc466a15a9a9ff5028f651e4c218b4f0f4f3aa0fd71"
CORPUS_HASH = "65e6c4d1835f806e4ebf62f7bd06820b4ff646abc0c73ad0037ac7ee6f7d54f7"
PREFIX = 24
WINDOW = 32


def read_rows(model, tokens, collect_values=False):
    """Each 32-character window has its own 24-character prefix and eight queries."""
    windows = tokens[: len(tokens) // WINDOW * WINDOW].reshape(-1, WINDOW)
    blocks, values = [], []
    for start in range(0, len(windows), 24):
        batch = windows[start:start + 24]
        model.forward(batch)
        blocks.append(np.stack([
            layer.mha.attn_weights[:, :, PREFIX:, :PREFIX].astype(np.float64)
            for layer in model.blocks
        ], axis=1))
        if collect_values:
            values.append(np.stack([
                layer.mha.V[:, :, :PREFIX, :].astype(np.float64) for layer in model.blocks
            ], axis=1))
    # window, layer, head, query, prefix position
    return np.concatenate(blocks), np.concatenate(values) if values else None


def optimal_supports(rows, cache_basis, probes):
    """Choose the best batched raw support for every held-out row."""
    rank, width = cache_basis.shape
    assert width == rows.shape[1] and 0 <= probes <= width
    residual = rows - (rows @ cache_basis.T) @ cache_basis
    if probes == 0:
        return np.empty((len(rows), 0), dtype=np.int64)
    if rank == 0:
        return np.argsort(-abs(residual), axis=1)[:, :probes]

    # Orthogonalize candidate coordinate directions against the cached span.
    # For a subset S and residual z, projection gains z_S' G_S^+ z_S.
    complement = np.eye(width) - cache_basis.T @ cache_basis
    candidates = np.array(list(combinations(range(width), probes)))
    best_gain = np.zeros(len(rows))
    best_subset = np.zeros((len(rows), probes), dtype=np.int64)
    for start in range(0, len(candidates), 96):
        subsets = candidates[start:start + 96]
        grams = complement[subsets[:, :, None], subsets[:, None, :]]
        inverses = np.linalg.pinv(grams, rcond=1e-12, hermitian=True)
        restricted = residual[:, subsets]
        gains = np.einsum("bsi,sij,bsj->bs", restricted, inverses, restricted)
        choice = np.argmax(gains, axis=1)
        gain = gains[np.arange(len(rows)), choice]
        improved = gain > best_gain
        best_gain[improved] = gain[improved]
        best_subset[improved] = subsets[choice[improved]]
    return best_subset


def greedy_supports(rows, basis, probes):
    """Select each raw coordinate by its incremental squared projection gain."""
    width = rows.shape[1]
    supports = np.empty((len(rows), probes), dtype=np.int64)
    gram = np.broadcast_to(np.eye(width) - basis.T @ basis, (len(rows), width, width)).copy()
    residual = rows - (rows @ basis.T) @ basis
    ids = np.arange(len(rows))
    for step in range(probes):
        variances = np.diagonal(gram, axis1=1, axis2=2)
        gain = np.divide(residual ** 2, variances,
                         out=np.full_like(residual, -np.inf), where=variances > 1e-12)
        index = np.argmax(gain, axis=1)
        supports[:, step] = index
        direction = gram[ids, index, :].copy()
        norm_sq = variances[ids, index]
        residual = residual - residual[ids, index, None] * direction / norm_sq[:, None]
        gram -= direction[:, :, None] * direction[:, None, :] / norm_sq[:, None, None]
    return supports


def projection(rows, basis, supports):
    """Orthogonal projection onto the union of the cached and selected rows."""
    base = (rows @ basis.T) @ basis
    if supports.shape[1] == 0:
        return base
    complement = np.eye(rows.shape[1]) - basis.T @ basis
    grams = complement[supports[:, :, None], supports[:, None, :]]
    partial = np.take_along_axis(rows - base, supports, axis=1)
    coef = np.einsum("bij,bj->bi", np.linalg.pinv(grams, rcond=1e-12, hermitian=True), partial)
    proj = base + np.einsum("bi,bij->bj", coef, complement[supports])
    # Independently check selected rows on the original least-squares system.
    for i in np.linspace(0, len(rows) - 1, min(7, len(rows)), dtype=int):
        observed = np.vstack([basis, np.eye(rows.shape[1])[supports[i]]])
        fitted = np.linalg.lstsq(observed.T, rows[i], rcond=1e-12)[0] @ observed
        np.testing.assert_allclose(proj[i], fitted, atol=2e-9, rtol=2e-8)
    return proj


def check_two_read_optimum(row, basis, claimed_error):
    """Validate the reported support optimum independently by direct least squares."""
    coordinates = np.eye(len(row))
    best = np.inf
    for i, j in combinations(range(len(row)), 2):
        observed = np.vstack([basis, coordinates[[i, j]]])
        fit = np.linalg.lstsq(observed.T, row, rcond=1e-12)[0] @ observed
        best = min(best, np.linalg.norm(row - fit))
    np.testing.assert_allclose(claimed_error, best, atol=2e-9, rtol=2e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    checkpoint = checkout / "checkpoints/shakespeare_char.npz"
    corpus = checkout / "data/input.txt"
    if revision != REVISION:
        raise ValueError(f"Expected upstream revision {REVISION}; found {revision}.")
    for file, digest in ((checkpoint, CHECKPOINT_HASH), (corpus, CORPUS_HASH)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected content hash for {file.name}.")
    sys.path.insert(0, str(checkout / "src"))
    from transformer import load_pretrained, split_data

    model, vocab = load_pretrained(checkpoint)
    model.set_training(False)
    tokens = np.array(vocab.encode(corpus.read_text(encoding="utf-8")), dtype=np.int64)
    train, test = split_data(tokens)
    train_rows, _ = read_rows(model, train)
    test_rows, test_values = read_rows(model, test, collect_values=True)
    n_windows, layers, heads, queries, width = test_rows.shape
    budgets = (2, 4)
    results = {(budget, m): [] for budget in budgets for m in range(budget + 1)}
    for layer in range(layers):
        for head in range(heads):
            fit = train_rows[:, layer, head].reshape(-1, width)
            evaluation = test_rows[:, layer, head].reshape(-1, width)
            # Per-head basis sees calibration windows only, never the held-out prompts.
            _, _, basis = np.linalg.svd(fit, full_matrices=False)
            row_norm = np.linalg.norm(evaluation, axis=1)
            # Values stay frozen too; this diagnostic is the head's actual prefix contribution.
            values = np.repeat(test_values[:, layer, head], queries, axis=0)
            actual = np.einsum("bi,bid->bd", evaluation, values)
            actual_energy = np.einsum("bd,bd->b", actual, actual)
            for (budget, m), records in results.items():
                cached, r = basis[:m], budget - m
                subsets = optimal_supports(evaluation, cached, r)
                approx = projection(evaluation, cached, subsets)
                err = np.linalg.norm(evaluation - approx, axis=1)
                if (m, r) == (2, 2):
                    check_two_read_optimum(evaluation[0], cached, err[0])
                linear_error = np.einsum("bi,bid->bd", evaluation - approx, values)
                output_error = np.einsum("bd,bd->b", linear_error, linear_error)
                greedy = projection(evaluation, cached, greedy_supports(evaluation, cached, r))
                top_support = np.argsort(-abs(evaluation), axis=1)[:, :r]
                raw_top = projection(evaluation, cached, top_support)
                greedy_rel = np.linalg.norm(evaluation - greedy, axis=1) / row_norm
                raw_top_rel = np.linalg.norm(evaluation - raw_top, axis=1) / row_norm
                assert np.all(err / row_norm <= greedy_rel + 1e-8)
                assert np.all(err / row_norm <= raw_top_rel + 1e-8)
                records.append(np.stack([err, err / row_norm, output_error, actual_energy,
                                        greedy_rel, raw_top_rel], axis=1).reshape(n_windows, queries, 6))

    summaries = []
    for (budget, m), records in results.items():
        errors = np.stack(records)
        baseline = np.stack(results[(budget, 0)])
        by_layer = errors[..., 1].reshape(layers, heads, n_windows, queries).mean(axis=(1, 2, 3))
        by_window = errors[..., 1].mean(axis=(0, 2))
        raw_by_window = baseline[..., 1].mean(axis=(0, 2))
        value_rrmse = np.sqrt(errors[..., 2].sum() / errors[..., 3].sum())
        summaries.append({
            "total_reads": budget, "cached": m, "raw": budget - m,
            "mean_absolute_error": float(errors[..., 0].mean()),
            "mean_relative_error": float(errors[..., 1].mean()),
            "p90_relative_error": float(np.quantile(errors[..., 1], 0.9)),
            "mean_relative_error_by_layer": by_layer.tolist(),
            "windows_beating_same_budget_raw_on_mean_relative_error": int(
                np.sum(by_window < raw_by_window - 1e-10)
            ),
            "actual_value_root_relative_squared_error": float(value_rrmse),
            "greedy_mean_relative_error": float(errors[..., 4].mean()),
            "largest_attention_routing_mean_relative_error": float(errors[..., 5].mean()),
        })
    print(json.dumps({
        "revision": revision, "weights_sha256": CHECKPOINT_HASH, "corpus_sha256": CORPUS_HASH,
        "prefix_characters": PREFIX,
        "window_characters": WINDOW, "calibration_windows": len(train_rows), "test_windows": n_windows,
        "layers": layers, "heads_per_layer": heads, "test_rows": n_windows * queries * heads * layers,
        "results": summaries,
    }, indent=2))


if __name__ == "__main__":
    main()
