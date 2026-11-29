"""Restricted-key controls for the four-value-read frozen attention experiment.

Use beside evidence_hybrid_rows.py. Pass the pinned NumPy model checkout as
the only argument. Calibration uses dense training rows. Held-out reference
rows are used exclusively for scoring.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from evidence_hybrid_rows import (
    CHECKPOINT_HASH, CORPUS_HASH, PREFIX, REVISION, WINDOW, greedy_supports,
    optimal_supports, projection,
)

ROUTES = [
    ("position", 0), ("query_ridge", 0), ("mean_keys", 0), ("mean_prefix", 0),
    ("pca", 2), ("shortlist", 3), ("pca", 4), ("shortlist", 6),
    ("pca", 8), ("shortlist", 12), ("codebook", 64), ("token_id", 0), ("dense", 0),
    ("packed_pca", 4), ("all_token_id", 0), ("token_ids_only", 0),
]


def windows(data):
    return data[:len(data) // WINDOW * WINDOW].reshape(-1, WINDOW)


def activations(model, ids):
    """Arrays are indexed by window, layer, head, position, and feature."""
    parts = [[], [], [], []]
    for start in range(0, len(ids), 24):
        model.forward(ids[start:start + 24])
        heads = [b.mha for b in model.blocks]
        for group, batch in zip(parts, (
            [h.Q[:, :, PREFIX:] for h in heads], [h.K for h in heads],
            [h.V[:, :, :PREFIX] for h in heads], [h.attn_weights[:, :, PREFIX:, :PREFIX] for h in heads],
        )):
            group.append(np.stack(batch, axis=1))
    return tuple(np.concatenate(group) for group in parts)


def check_causal_features(model, ids, frozen):
    """Compare the full-window activations with real truncated forward passes."""
    worst = 0.0
    for end in range(PREFIX, WINDOW + 1):
        model.forward(ids[:, :end])
        for layer, block in enumerate(model.blocks):
            keys = block.mha.K
            error = np.max(np.abs(keys - frozen[1][:, layer, :, :end]))
            worst = max(worst, float(error))
            np.testing.assert_allclose(keys, frozen[1][:, layer, :, :end], atol=1e-10, rtol=1e-10)
            if end == PREFIX:
                np.testing.assert_allclose(block.mha.V, frozen[2][:, layer], atol=1e-10, rtol=1e-10)
            else:
                q = block.mha.Q[:, :, -1]
                np.testing.assert_allclose(q, frozen[0][:, layer, :, end - PREFIX - 1],
                                           atol=1e-10, rtol=1e-10)
    return worst


def nearest(keys, centers):
    return np.argmax(keys @ centers.T - 0.5 * np.sum(centers ** 2, axis=1), axis=-1).astype(np.uint8)


def codebook(keys):
    data = keys.reshape(-1, keys.shape[-1])
    centers = data[np.random.default_rng(317).choice(len(data), 64, replace=False)].copy()
    for _ in range(20):
        labels = nearest(data, centers)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, data)
        count = np.bincount(labels, minlength=len(centers))
        occupied = count > 0
        centers[occupied] = sums[occupied] / count[occupied, None]
    return centers


def scalar_centers(projected):
    """Calibrate four scalar reconstruction levels per principal component."""
    centers = np.quantile(projected, [0.125, 0.375, 0.625, 0.875], axis=0).T
    for j, levels in enumerate(centers):
        x = projected[:, j]
        for _ in range(15):
            labels = np.searchsorted((levels[1:] + levels[:-1]) / 2, x)
            for i in range(len(levels)):
                if np.any(labels == i):
                    levels[i] = x[labels == i].mean()
    return centers


def token_table(keys, tokens, vocab):
    """Pool rare token-position pairs with a four-observation token-effect prior."""
    positions, width = keys.shape[1:]
    mean = keys.mean(axis=0)
    effects, counts = np.zeros((vocab, width)), np.zeros(vocab)
    np.add.at(effects, tokens.ravel(), (keys - mean).reshape(-1, width))
    np.add.at(counts, tokens.ravel(), 1)
    prior = mean[:, None] + effects[None] / np.maximum(counts, 1)[None, :, None]
    sums, sizes = np.zeros_like(prior), np.zeros((positions, vocab))
    pos = np.broadcast_to(np.arange(positions), tokens.shape)
    np.add.at(sums, (pos.ravel(), tokens.ravel()), keys.reshape(-1, width))
    np.add.at(sizes, (pos.ravel(), tokens.ravel()), 1)
    return (sums + 4 * prior) / (sizes[:, :, None] + 4)


@dataclass
class Weights:
    position: np.ndarray
    ridge: list
    means: np.ndarray
    axes: np.ndarray
    scalar_levels: np.ndarray
    centers: np.ndarray
    tokens: np.ndarray
    queries: np.ndarray
    basis: np.ndarray


def calibrate(q, k, p, ids, vocab, first_layer_tables):
    pos = p.mean(axis=0)
    ridge = []
    for t in range(len(pos)):
        qt = q[:, t]
        scale = np.maximum(qt.std(axis=0), 1e-12)
        z = (qt - qt.mean(axis=0)) / scale
        gram = z.T @ z + 0.1 * len(z) * np.eye(z.shape[1])
        W = np.linalg.solve(gram, z.T @ (p[:, t] - pos[t])) / scale[:, None]
        ridge.append((W, pos[t] - qt.mean(axis=0) @ W))
    mean = k.mean(axis=0)
    centered = (k[:, :PREFIX] - mean[:PREFIX]).reshape(-1, k.shape[-1])
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    levels = scalar_centers(centered @ axes[:4].T)
    _, _, basis = np.linalg.svd(p.reshape(-1, PREFIX), full_matrices=False)
    if first_layer_tables is None:
        keys, queries = token_table(k, ids, vocab), token_table(q, ids[:, PREFIX:], vocab)
    else:
        keys, queries = first_layer_tables
    return Weights(pos, ridge, mean, axes, levels, codebook(k[:, :PREFIX]), keys, queries, basis[:2])


class KeyMemory:
    """Kept separately per window. Every accessed dynamic prefix item is counted."""

    def __init__(self, data):
        self.data = data
        self.bytes = self.positions = 0

    def read(self, index):
        result = self.data[index]
        self.bytes += result.nbytes
        self.positions += len(result)
        return result


def encode(kind, size, weights, keys, ids):
    if kind == "pca":
        return (keys - weights.means[:PREFIX]) @ weights.axes[:size].T
    if kind == "codebook":
        return nearest(keys, weights.centers)
    if kind == "packed_pca":
        components = (keys - weights.means[:PREFIX]) @ weights.axes[:4].T
        packed = np.zeros(keys.shape[:-1], dtype=np.uint8)
        for j, levels in enumerate(weights.scalar_levels):
            code = np.searchsorted((levels[1:] + levels[:-1]) / 2, components[..., j])
            packed |= code.astype(np.uint8) << (2 * j)
        return packed
    if kind in ("token_id", "all_token_id", "token_ids_only"):
        return ids
    if kind in ("shortlist", "dense"):
        return keys
    return None


def route(kind, size, w, step, q, local, memory):
    """Return candidate row, score MACs, and public parameter bytes referenced."""
    if kind == "position":
        assert q is None and local is None and memory is None
        return w.position[step], 0, w.position[step].nbytes
    if kind == "query_ridge":
        assert local is None and memory is None
        weight, bias = w.ridge[step]
        return q @ weight + bias, weight.size, weight.nbytes + bias.nbytes
    if kind == "mean_keys":
        assert local is None and memory is None
        keys = w.means[PREFIX:PREFIX + step + 1]
        suffix, static_bytes = keys @ q, keys.nbytes
    elif kind in ("all_token_id", "token_ids_only"):
        assert local.dtype == np.uint8
        if kind == "token_ids_only":
            assert q is None
            q = w.queries[step, local[-1]]
        keys = w.tokens[np.arange(PREFIX, PREFIX + step + 1), local]
        suffix, static_bytes = keys @ q, keys.nbytes
        if kind == "token_ids_only":
            static_bytes += q.nbytes
    else:
        suffix, static_bytes = local @ q, 0
    macs = len(suffix) * len(q)
    if kind == "codebook":
        lut = w.centers @ q
        prefix = lut[memory.read(slice(None))]
        macs += w.centers.size
        static_bytes += w.centers.nbytes
    elif kind == "dense":
        prefix = memory.read(slice(None)) @ q
        macs += PREFIX * len(q)
    elif kind in ("token_id", "all_token_id", "token_ids_only"):
        proto = w.tokens[np.arange(PREFIX), memory.read(slice(None))]
        prefix = proto @ q
        macs += proto.size
        static_bytes += proto.nbytes
    else:
        means = w.means[:PREFIX]
        prefix = means @ q
        macs += means.size
        static_bytes += means.nbytes
        if kind in ("pca", "packed_pca"):
            axes = w.axes[:size]
            metadata = memory.read(slice(None))
            if kind == "packed_pca":
                metadata = np.stack([levels[(metadata >> (2 * j)) & 3]
                                     for j, levels in enumerate(w.scalar_levels)], axis=-1)
                static_bytes += w.scalar_levels.nbytes
            prefix += metadata @ (axes @ q)
            macs += size * (len(q) + PREFIX)
            static_bytes += axes.nbytes
        if kind == "shortlist":
            selected = np.argsort(-prefix)[:size]
            prefix[selected] = memory.read(selected) @ q
            macs += size * len(q)
    logits = np.concatenate([prefix, suffix]) / np.sqrt(len(q))
    weight = np.exp(logits - logits.max())
    return weight[:PREFIX] / weight.sum(), macs, static_bytes


def batch_route(w, q, k, ids, name, size):
    kind = "pca" if name == "wrong_window_pca" else name
    data = encode(kind, size, w, k[:, :PREFIX], ids[:, :PREFIX])
    if name == "wrong_window_pca":
        data = np.roll(data, len(q) // 2, axis=0)
    estimates, cost = np.empty((*q.shape[:2], PREFIX), dtype=q.dtype), np.zeros(7)
    for i, sequence in enumerate(q):
        mem = None if data is None else KeyMemory(data[i])
        for t, query in enumerate(sequence):
            supplied = None if kind in ("position", "token_ids_only") else query
            if kind in ("all_token_id", "token_ids_only"):
                local = ids[i, PREFIX:PREFIX + t + 1]
            elif kind in ("position", "query_ridge", "mean_keys"):
                local = None
            else:
                local = k[i, PREFIX:PREFIX + t + 1]
            estimates[i, t], macs, static = route(kind, size, w, t, supplied, local, mem)
            cost += (0, 0, 0 if local is None else local.nbytes,
                     0 if supplied is None else supplied.nbytes, macs, static,
                     0 if mem is None else mem.data.nbytes)
        if mem is not None:
            cost[:2] += mem.bytes, mem.positions
    return estimates, cost


def evaluation(p, estimated, basis, values, optimum):
    count, steps, width = estimated.shape
    true, candidate = p.reshape(-1, width), estimated.reshape(-1, width)
    selected = greedy_supports(candidate, basis, 2)
    row = projection(candidate, basis, selected)
    same_addresses = projection(true, basis, selected)
    # Actual decoder gets two cached and two selected value vectors. Its
    # coefficients are learned from the candidate, even when the true row differs.
    cached = np.einsum("mi,wid->wmd", basis, values)
    ids = np.repeat(np.arange(count), steps)
    output = []
    for i, support in enumerate(selected):
        rows = np.vstack([basis, np.eye(width)[support]])
        alpha = np.linalg.lstsq(rows.T, candidate[i], rcond=1e-12)[0]
        output.append(alpha[:2] @ cached[ids[i]] + alpha[2:] @ values[ids[i], support])
    actual = np.einsum("bi,bid->bd", true, values[ids])
    np.testing.assert_allclose(output, np.einsum("bi,bid->bd", row, values[ids]), atol=2e-10)
    se = lambda a: np.sum(a ** 2, axis=-1)
    address, coef = se(true - same_addresses) - optimum, se(row - same_addresses)
    np.testing.assert_allclose(se(true - row), optimum + address + coef, atol=1e-10)
    assert np.min(address) >= -1e-11
    squares = np.array([se(true - row), se(true), se(actual - output), se(actual), address, coef])
    return squares.reshape(6, count, steps).sum(axis=-1).T


def check_shortlist_observations(weights, q, k, ids):
    """Hold the frozen query fixed and perturb keys the first shortlist query cannot see."""
    selected = np.argsort(-(weights.means[:PREFIX] @ q[0, 0]))[:3]
    unread = np.setdiff1d(np.arange(PREFIX), selected)

    def first(keys):
        estimates, _ = batch_route(weights, q[:1], keys, ids[:1], "shortlist", 3)
        return estimates[0, 0]

    original = first(k[:1])
    altered = k[:1].copy()
    altered[0, unread] += 100
    np.testing.assert_array_equal(original, first(altered))
    altered = k[:1].copy()
    altered[0, PREFIX + 1:] -= 100
    np.testing.assert_array_equal(original, first(altered))


def load_fixture(checkout):
    """Load the pinned model and two chronologically disjoint sets of complete windows."""
    checkout = checkout.resolve()
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise ValueError(f"Expected checkpoint repository commit {REVISION}.")
    checkpoint, corpus = checkout / "checkpoints/shakespeare_char.npz", checkout / "data/input.txt"
    for file, expected in ((checkpoint, CHECKPOINT_HASH), (corpus, CORPUS_HASH)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected content hash for {file.name}.")
    sys.path.insert(0, str(checkout / "src"))
    from transformer import load_pretrained, split_data

    model, vocab = load_pretrained(checkpoint)
    model.set_training(False)
    vocab_size = len(vocab.chars)
    assert vocab_size <= 256
    train_ids, test_ids = map(windows, split_data(np.array(vocab.encode(corpus.read_text()), dtype=np.uint8)))
    assert not {tuple(row[:PREFIX]) for row in train_ids} & {tuple(row[:PREFIX]) for row in test_ids}
    model.forward(np.tile(np.arange(vocab_size)[:, None], (1, WINDOW)))
    head = model.blocks[0].mha
    first_layer = list(zip(head.K.transpose(1, 2, 0, 3), head.Q[:, :, PREFIX:].transpose(1, 2, 0, 3)))
    return model, vocab_size, train_ids, test_ids, first_layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    model, vocab_size, train_ids, test_ids, first_layer = load_fixture(parser.parse_args().checkout)
    train, test = activations(model, train_ids), activations(model, test_ids)
    max_key_error = check_causal_features(model, test_ids, test)
    controls = ROUTES + [("wrong_window_pca", 2)]
    stats = {pair: [] for pair in controls}
    traffic = {pair: [] for pair in controls}
    for layer in range(3):
        for head in range(4):
            train_q, train_k, _, train_p = [a[:, layer, head] for a in train]
            q, k, v, target = [a[:, layer, head] for a in test]
            w = calibrate(train_q, train_k, train_p, train_ids, vocab_size,
                          first_layer[head] if layer == 0 else None)
            check_shortlist_observations(w, q, k, test_ids)
            flat = target.reshape(-1, PREFIX)
            best = projection(flat, w.basis, optimal_supports(flat, w.basis, 2))
            optimum = np.sum((flat - best) ** 2, axis=1)
            for name, size in controls:
                kind = "pca" if name == "wrong_window_pca" else name
                estimates, cost = batch_route(w, q, k, test_ids, name, size)
                if kind == "token_ids_only":
                    hidden_result, _ = batch_route(w, np.full_like(q, np.nan), np.full_like(k, np.nan),
                                                    test_ids, name, size)
                    np.testing.assert_array_equal(estimates, hidden_result)
                if kind == "dense" or (kind in ("token_id", "all_token_id", "token_ids_only") and layer == 0):
                    np.testing.assert_allclose(estimates, target, atol=2e-13, rtol=2e-10)
                stats[name, size].append(evaluation(target, estimates, w.basis, v, optimum))
                traffic[name, size].append(cost / np.prod(target.shape[:2]))
    names = ["prefix_dynamic_bytes", "prefix_positions", "suffix_dynamic_bytes", "query_bytes",
             "score_macs", "static_parameter_bytes_referenced", "resident_prefix_key_bytes"]
    results = {}
    for method, records in stats.items():
        records = np.array(records)
        by_window = records.sum(axis=0)
        totals = by_window.sum(axis=0)
        by_layer = records.reshape(3, 4, len(test_ids), 6).sum(axis=(1, 2))
        leave_out = [totals - by_window[idx].sum(axis=0)
                     for idx in np.array_split(np.arange(len(test_ids)), 5)]
        ratios = [np.sqrt(row[2] / row[3]) for row in leave_out]
        results["_".join(map(str, method))] = {
            "row_rrmse": np.sqrt(totals[0] / totals[1]),
            "value_rrmse": np.sqrt(totals[2] / totals[3]),
            "value_rrmse_by_layer": np.sqrt(by_layer[:, 2] / by_layer[:, 3]).tolist(),
            "omit_one_contiguous_block_value_rrmse_range": [min(ratios), max(ratios)],
            "address_excess_over_true_row_energy": totals[4] / totals[1],
            "coefficient_excess_over_true_row_energy": totals[5] / totals[1],
            "per_head_query": dict(zip(names, np.mean(traffic[method], axis=0))),
        }
    print(json.dumps({"revision": REVISION, "checkpoint_sha256": CHECKPOINT_HASH, "corpus_sha256": CORPUS_HASH,
                      "dtype": str(test[0].dtype), "calibration_windows": len(train_ids),
                      "held_out_windows": len(test_ids), "rows": int(np.prod(test[0].shape[:-1])),
                      "value_bytes_per_query": 4 * test[2].shape[-1] * test[2].itemsize,
                      "distinct_prefix_overlap_between_splits": 0,
                      "heads_passing_shortlist_unread_and_future_key_controls": 12,
                      "token_only_control_erased_all_held_out_query_and_key_activations": True,
                      "max_abs_key_error_under_truncated_forward": max_key_error, "results": results}, indent=2))


if __name__ == "__main__":
    main()
