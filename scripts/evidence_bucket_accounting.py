"""Replay matched short-prefix readers while charging every key-bucket lookup."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from evidence_routes import Document, fit_alignment, signs
from evidence_fullkey_dictionary import (
    HOPS,
    KEY_CAP,
    LENGTH,
    MODEL_SEED,
    VALUE_CAP,
    WIDTH,
)


def softmax(aligned, keys, values):
    logits = aligned @ keys.T / np.sqrt(WIDTH)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return signs((weights / weights.sum(axis=1, keepdims=True)) @ values)


def measured(doc, initial, starts, weight, expanding):
    # Stable grouping produces the same within-bucket order as the original flatnonzero index.
    powers = 1 << np.arange(10)
    ids = (doc.keys[:, : len(powers)] > 0) @ powers
    order = np.argsort(ids, kind="stable")
    offsets = np.insert(np.cumsum(np.bincount(ids, minlength=1024)), 0, 0)
    values = np.column_stack([doc.addresses[doc.edges], doc.payload])
    current, endpoints = initial, starts
    counters = np.zeros((4, len(starts)), dtype=np.int32)
    for hop in range(HOPS + 1):
        aligned = current @ weight
        coarse = (aligned[:, : len(powers)] > 0) @ powers
        output = np.ones((len(starts), WIDTH + 1), dtype=np.float32)
        counters[2:] += 1

        def apply(batch, rows):
            if len(batch) and len(rows):
                output[batch] = softmax(aligned[batch], doc.keys[rows], values[rows])
                counters[0, batch] += len(rows)
                counters[1, batch] += len(rows)

        for bucket in np.unique(coarse):
            batch = np.flatnonzero(coarse == bucket)
            base = order[offsets[bucket] : offsets[bucket + 1]]
            if not expanding:
                apply(batch, base)
                continue
            close = np.zeros(len(batch), dtype=bool)
            if len(base):
                close = (signs(aligned[batch]) @ doc.keys[base].T).max(axis=1) >= 30
                counters[1, batch] += len(base)
            apply(batch[close], base)
            if np.any(~close):
                more = [
                    order[offsets[bucket ^ delta] : offsets[(bucket ^ delta) + 1]]
                    for delta in powers
                ]
                unresolved = batch[~close]
                counters[2, unresolved] += len(powers)
                counters[3, unresolved] += len(powers) + sum(len(x) > 0 for x in more)
                apply(unresolved, np.concatenate([base, *more]))
        current = output[:, :-1]
        if hop != HOPS:
            endpoints = doc.edges[endpoints]
    correct = np.logical_and.accumulate(output[:, -1] == doc.payload[endpoints])
    return correct, counters.cumsum(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    fit = np.random.default_rng(MODEL_SEED)
    perm = fit.permutation(WIDTH)
    orient = signs(fit.standard_normal(WIDTH))
    weight = fit_alignment(fit, WIDTH, perm, orient, 250, 32)
    with args.original.open() as source:
        old = {
            (int(r["document"]), r["reader"], int(r["facts"])): (
                int(r["all_bits_correct"]),
                int(r["value_rows"]),
                int(r["key_scores"]),
            )
            for r in csv.DictReader(source)
        }
    by_method = {name: [] for name in ("indexed softmax", "expanding index")}
    for index in range(512):
        rng = np.random.default_rng(np.random.SeedSequence([29711, index]))
        doc = Document.sample(rng, LENGTH, WIDTH, perm, orient)
        starts = rng.choice(LENGTH, 32, replace=False)
        initial = doc.addresses[starts].copy()
        for a in initial:
            a[rng.choice(WIDTH, 1, replace=False)] *= -1
        for name in by_method:
            correct, counts = measured(
                doc, initial, starts, weight, name == "expanding index"
            )
            for k, (bit, value, scored) in enumerate(
                zip(correct, counts[0], counts[1]), 1
            ):
                assert (bit, value, scored) == old[index, name, k], (
                    index,
                    name,
                    k,
                    bit,
                    value,
                    scored,
                    old[index, name, k],
                )
            by_method[name].append((correct, counts))
    summary = {}
    for name, data in by_method.items():
        correct, c = map(np.stack, zip(*data))
        admitted = correct & (c[:, 0] <= VALUE_CAP)
        summary[name] = dict(
            verified_original_document_widths=correct.size,
            original=(admitted & (c[:, 1] <= KEY_CAP)).sum(axis=0).tolist(),
            plus_bucket_lookups=(admitted & (c[:, 1] + c[:, 2] <= KEY_CAP))
            .sum(axis=0)
            .tolist(),
            plus_literal_dict_touches=(admitted & (c[:, 1] + c[:, 3] <= KEY_CAP))
            .sum(axis=0)
            .tolist(),
            mean_values=c[:, 0].mean(axis=0).tolist(),
            mean_scores=c[:, 1].mean(axis=0).tolist(),
            mean_bucket_lookups=c[:, 2].mean(axis=0).tolist(),
        )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
