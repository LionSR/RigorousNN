"""Transfer the frozen token-ID router and its calibration-selected value allocation.

Supply the pinned decoder checkout followed by the pinned char-rnn checkout.
Online routing uses only token identities and their positions.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evidence_key_routing import (
    PREFIX, REVISION, WINDOW, activations, batch_route, calibrate, load_fixture,
)
from evidence_born_cut import SHAKESPEARE, TEXT_SHA, check_file, check_revision
from evidence_router_allocation import errors_for_allocations

WINDOWS_PER_QUARTER = 256


def panels(text, supplied, char_ids):
    """Select evenly spaced eligible windows from each chronological quarter."""
    original = {supplied[i:i + PREFIX] for i in range(len(supplied) - PREFIX + 1)}
    strata = [[] for _ in range(4)]
    seen, excluded = set(), dict(out_of_vocab=0, original_24gram=0, duplicate_prefix=0)
    for start in range(0, len(text) - WINDOW + 1, WINDOW):
        window = text[start:start + WINDOW]
        if not all(c in char_ids for c in window):
            excluded['out_of_vocab'] += 1
        elif any(window[j:j + PREFIX] in original for j in range(WINDOW - PREFIX + 1)):
            excluded['original_24gram'] += 1
        elif window[:PREFIX] in seen:
            excluded['duplicate_prefix'] += 1
        else:
            seen.add(window[:PREFIX])
            strata[start * 4 // len(text)].append(start)
    result, all_starts = [], []
    for starts in strata:
        assert len(starts) >= WINDOWS_PER_QUARTER
        midpoints = (2 * np.arange(WINDOWS_PER_QUARTER) + 1) * len(starts) // (2 * WINDOWS_PER_QUARTER)
        selected = np.array(starts)[midpoints]
        all_starts.extend(selected)
        result.append(np.array([[char_ids[c] for c in text[i:i + WINDOW]] for i in selected], dtype=np.uint8))
    assert np.min(np.diff(all_starts)) >= WINDOW
    assert len(all_starts) == len(set(all_starts)) == 4 * WINDOWS_PER_QUARTER
    return result, [len(s) for s in strata], excluded, np.array(all_starts, dtype='<u4')


def score(weights, axes, batch, ids, per_window=False):
    q, k, values, row = batch
    estimate, _ = batch_route(weights, np.full_like(q, np.nan), np.full_like(k, np.nan), ids, 'token_ids_only', 0)
    return errors_for_allocations(estimate, row, values, axes, per_window=per_window)


def summarize(errors, energies, ranks):
    fixed = np.sqrt(errors.sum(axis=0) / energies.sum())
    selected = errors[np.arange(len(ranks)), ranks]
    locked = np.sqrt(selected.sum() / energies.sum())
    return dict(raw4=float(fixed[0]), fixed_2plus2=float(fixed[2]), locked=float(locked), cache4=float(fixed[4]),
                by_layer_locked=np.sqrt(selected.reshape(3, 4).sum(axis=1) / energies.reshape(3, 4).sum(axis=1)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('decoder', type=Path)
    parser.add_argument('external', type=Path)
    args = parser.parse_args()
    check_revision(args.external, SHAKESPEARE)
    external_file = args.external / 'data/tinyshakespeare/input.txt'
    check_file(external_file, TEXT_SHA)
    model, vocab, train, _, first = load_fixture(args.decoder)
    supplied = (args.decoder / 'data/input.txt').read_text(encoding='utf-8')
    char_ids = {c: i for i, c in enumerate(sorted(set(supplied)))}
    assert np.array_equal(train.ravel(), [char_ids[c] for c in supplied[:train.size]])
    train_vec = activations(model, train)
    split = len(train) * 4 // 5
    heads, ranks = [], []
    for layer in range(3):
        for head in range(4):
            q, k, values, p = [a[:, layer, head] for a in train_vec]
            static = first[head] if layer == 0 else None
            dev_fit = calibrate(q[:split], k[:split], p[:split], train[:split], vocab, static)
            _, _, dev_axes = np.linalg.svd(p[:split].reshape(-1, PREFIX), full_matrices=False)
            losses, _ = score(dev_fit, dev_axes, (q[split:], k[split:], values[split:], p[split:]), train[split:])
            ranks.append(int(np.argmin(losses)))
            full_fit = calibrate(q, k, p, train, vocab, static)
            _, _, full_axes = np.linalg.svd(p.reshape(-1, PREFIX), full_matrices=False)
            heads.append((full_fit, full_axes))
    groups, eligible, excluded, starts = panels(external_file.read_text(encoding='utf-8'), supplied, char_ids)
    errors, energies, rank_array = [], [], np.array(ranks)
    for ids in groups:
        data = activations(model, ids)
        head_errors, head_energies = [], []
        for h, (weights, axes) in enumerate(heads):
            batch = [a[:, h // 4, h % 4] for a in data]
            squared, energy = score(weights, axes, batch, ids, per_window=True)
            head_errors.append(squared)
            head_energies.append(energy)
        errors.append(head_errors)
        energies.append(head_energies)
    # Match allocations on the same prompt across all heads and queries.
    squared = np.array(errors)
    windows_by_head = squared.transpose(0, 2, 1, 3).reshape(-1, len(heads), 5)
    fixed = windows_by_head.sum(axis=1)
    locked = windows_by_head[:, np.arange(len(heads)), rank_array].sum(axis=1)
    paired_wins = dict(fixed2plus2_over_raw4=int(np.sum(fixed[:, 2] < fixed[:, 0])),
                       locked_over_raw4=int(np.sum(locked < fixed[:, 0])),
                       locked_over_fixed2plus2=int(np.sum(locked < fixed[:, 2])),
                       locked_over_cache4=int(np.sum(locked < fixed[:, 4])))
    by_quarter = squared.sum(axis=2)
    energy_by_quarter = np.array(energies).sum(axis=2)
    print(json.dumps({
        "decoder_revision": REVISION,
        "external_revision": SHAKESPEARE, "external_sha256": TEXT_SHA,
        "source_window_starts_u32_le_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
        "eligible_windows_by_quarter": eligible, "excluded_windows": excluded,
        "selected_windows_per_quarter": WINDOWS_PER_QUARTER,
        "held_out_rows": len(starts) * (WINDOW - PREFIX) * len(heads),
        "inner_fit_windows": split, "inner_selection_windows": len(train) - split, "refit_windows": len(train),
        "locked_cached_values_per_head": rank_array.reshape(3, 4).tolist(),
        "windows_with_strictly_lower_actual_output_squared_error": paired_wins,
        "pooled": summarize(by_quarter.sum(axis=0), energy_by_quarter.sum(axis=0), rank_array),
        "by_quarter": [summarize(err, norm, rank_array) for err, norm in zip(by_quarter, energy_by_quarter)],
    }, indent=2))


if __name__ == '__main__':
    main()
