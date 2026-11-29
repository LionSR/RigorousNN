"""Calibration-only choice of cached vs raw value reads for each frozen head.

Run beside evidence_key_routing.py and evidence_hybrid_rows.py on the same model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence_key_routing import (
    PREFIX, REVISION, activations, batch_route, calibrate, greedy_supports, load_fixture, projection,
)

ROUTERS = [("query_ridge", 0), ("pca", 2), ("shortlist", 3),
           ("packed_pca", 4), ("codebook", 64), ("token_id", 0), ("all_token_id", 0),
           ("token_ids_only", 0), ("dense", 0)]


def errors_for_allocations(candidates, target, values, basis, *, per_window=False):
    estimated = candidates.reshape(-1, PREFIX)
    ground_truth = np.einsum("wfn,wnd->wfd", target, values)
    axes = (1, 2) if per_window else None
    norm = np.sum(ground_truth ** 2, axis=axes)
    errors = []
    for cached in range(5):
        summary = basis[:cached]
        supports = greedy_supports(estimated, summary, 4 - cached)
        fitted = projection(estimated, summary, supports).reshape(target.shape)
        # Audit actual vector reads for one independently chosen evaluation row.
        window, step = len(values) // 2, target.shape[1] // 2
        selected = supports[window * target.shape[1] + step]
        obs = np.vstack([summary, np.eye(PREFIX)[selected]])
        coeff = np.linalg.lstsq(obs.T, candidates[window, step], rcond=1e-12)[0]
        readout = coeff[:cached] @ (summary @ values[window]) + coeff[cached:] @ values[window, selected]
        np.testing.assert_allclose(readout, fitted[window, step] @ values[window], atol=1e-10)
        error = np.einsum("wfn,wnd->wfd", target - fitted, values)
        errors.append(np.sum(error ** 2, axis=axes))
    return np.stack(errors, axis=-1), norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    model, vocab_size, train, test, first = load_fixture(p.parse_args().checkout)
    train_vec, test_vec = activations(model, train), activations(model, test)
    split = len(train) * 4 // 5
    out = {route: [] for route in ROUTERS}
    for layer in range(3):
        for head in range(4):
            tq, tk, tv, tp = [a[:, layer, head] for a in train_vec]
            eq, ek, ev, ep = [a[:, layer, head] for a in test_vec]
            first_tables = first[head] if layer == 0 else None
            round_data = [
                (tq[:split], tk[:split], tp[:split], train[:split],
                 tq[split:], tk[split:], tv[split:], tp[split:], train[split:]),
                (tq, tk, tp, train, eq, ek, ev, ep, test),
            ]
            locked = {}
            for stage, (fq, fk, fp, fit_ids, q, k, v, target, ids) in enumerate(round_data):
                cal = calibrate(fq, fk, fp, fit_ids, vocab_size, first_tables)
                _, _, axes = np.linalg.svd(fp.reshape(-1, PREFIX), full_matrices=False)
                for route in ROUTERS:
                    predicted, _ = batch_route(cal, q, k, ids, *route)
                    errors, norm = errors_for_allocations(predicted, target, v, axes)
                    if stage == 0:
                        locked[route] = int(np.argmin(errors))
                    else:
                        out[route].append((locked[route], errors, norm))
    value_vec_bytes = test_vec[2].shape[-1] * test_vec[2].itemsize
    summary = {}
    for route, rows in out.items():
        allocation, sq_error, norm = zip(*rows)
        sq_error = np.array(sq_error)
        norm = np.array(norm)
        selected = sq_error[np.arange(len(sq_error)), allocation]
        cached = np.array(allocation).reshape(3, 4)
        # A head with any raw probes keeps the entire prefix available after prefill.
        resident_vectors = cached + PREFIX * (cached < 4)
        summary["_".join(map(str, route))] = {
            "held_out_value_rrmse_fixed_cache_ranks_zero_through_four":
                np.sqrt(sq_error.sum(axis=0) / norm.sum()).tolist(),
            "held_out_value_rrmse_with_locked_rank": float(np.sqrt(selected.sum() / norm.sum())),
            "calibration_selected_values_cached_per_head": cached.tolist(),
            "resident_value_vectors_per_head_under_locked_allocation": resident_vectors.tolist(),
            "resident_value_bytes_total_under_locked_allocation":
                int(resident_vectors.sum()) * value_vec_bytes,
            "held_out_value_rrmse_by_layer_with_locked_rank":
                np.sqrt(selected.reshape(3, 4).sum(axis=1) / norm.reshape(3, 4).sum(axis=1)).tolist(),
        }
    print(json.dumps({"revision": REVISION, "inner_fit_windows": split, "inner_selection_windows": len(train) - split,
                      "refit_windows": len(train), "held_out_windows": len(test), "routes": summary}, indent=2))


if __name__ == "__main__":
    main()
