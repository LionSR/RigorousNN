"""Two disjoint 12-bit public posting indexes for exact/radius-one 32-bit retrieval.

Use beside evidence_fullkey_dictionary.py and evidence_routes.py. All pointer accesses
share the frozen query alignment. Slot counters charge two directory offsets per
bucket and one posting plus one packed key for every examined row, including duplicates.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from evidence_routes import Document, fit_alignment, signs
from evidence_fullkey_dictionary import (
    HOPS,
    KEY_CAP,
    LENGTH,
    MODEL_SEED,
    POWERS,
    VALUE_CAP,
    WIDTH,
    pack,
    uniform_alignment,
)

PANELS = {"matched": (29711, 512, 32), "independent": (941137, 512, 128)}
MASK = (1 << 12) - 1


class MultiIndex:
    def __init__(self, keys):
        self.words = pack(keys)
        self.csr = []
        for shift in (0, 12):
            labels = (self.words >> shift) & MASK
            offsets = np.insert(
                np.cumsum(np.bincount(labels, minlength=MASK + 1)), 0, 0
            ).astype(np.uint16)
            postings = np.argsort(labels, kind="stable").astype(np.uint16)
            self.csr.append((offsets, postings))
        self.resident_bytes = self.words.nbytes + sum(
            a.nbytes + b.nbytes for a, b in self.csr
        )
        assert self.resident_bytes == 81924

    def read(self, word, aligned, audit):
        first = word & MASK
        candidates = []
        traversed = inspected = duplicate = 0
        for bucket_number, (offsets, postings) in enumerate(self.csr):
            label = first if bucket_number == 0 else (word >> 12) & MASK
            left, right = int(offsets[label]), int(offsets[label + 1])
            traversed += 2
            for loc in range(left, right):
                row = int(postings[loc])
                key = int(self.words[row])
                inspected += 1
                if key == word:
                    # Exact keys live in both directories and are always found in the first one.
                    assert bucket_number == 0
                    return row, (traversed, inspected, inspected, 0, duplicate, 0)
                if bucket_number and (key & MASK) == first:
                    duplicate += 1
                    continue
                delta = key ^ word
                if (delta & (delta - 1)) == 0:
                    candidates.append((delta, row, key))
        if audit:
            xor = self.words ^ np.uint32(word)
            truth = set(np.flatnonzero((xor & (xor - np.uint32(1))) == 0))
            assert truth == {row for _, row, _ in candidates}
        if len(candidates) <= 1:
            return (candidates[0][1] if candidates else -1), (
                traversed,
                inspected,
                inspected,
                0,
                duplicate,
                0,
            )
        # Match the full-key dictionary's deterministic increasing-flipped-bit tie order.
        candidates.sort()
        listed = np.array([v[2] for v in candidates], dtype=np.uint32)
        bipolar = np.where(listed[:, None] & POWERS, np.float32(1), np.float32(-1))
        strength = np.einsum("d,nd->n", aligned, bipolar)
        return candidates[np.argmax(strength)][1], (
            traversed,
            inspected,
            inspected,
            len(candidates),
            duplicate,
            1,
        )


def trial(rng, facts, permutation, orientation, weight, audit):
    doc = Document.sample(rng, LENGTH, WIDTH, permutation, orientation)
    starts = rng.choice(LENGTH, facts, replace=False)
    query = doc.addresses[starts].copy()
    for addr in query:
        addr[rng.choice(WIDTH, 1, replace=False)] *= -1
    index = MultiIndex(doc.keys)
    expected = starts
    counts = np.zeros((8, facts), dtype=int)
    pathways = []
    for hop in range(HOPS + 1):
        aligned = query @ weight
        selected = np.empty(facts, dtype=np.int32)
        for i, w in enumerate(pack(aligned)):
            selected[i], local = index.read(int(w), aligned[i], audit)
            counts[:6, i] += local
        valid = selected >= 0
        counts[6] += valid
        counts[7] += selected != expected
        pathways.append(selected)
        output = np.ones(facts, dtype=np.float32)
        output[valid] = doc.payload[selected[valid]]
        query = np.ones((facts, WIDTH), dtype=np.float32)
        query[valid] = doc.addresses[doc.edges[selected[valid]]]
        if hop < HOPS:
            expected = doc.edges[expected]
    correct = np.logical_and.accumulate(output == doc.payload[expected])
    counts = np.cumsum(counts, axis=1)
    seen = set()
    unique = []
    for path in np.stack(pathways, axis=1):
        seen.update(int(w) for w in path if w >= 0)
        unique.append(len(seen))
    return correct, np.vstack([counts, counts[6] - unique])


COUNTS = (
    "directory_offset_reads",
    "posting_reads",
    "packed_key_reads",
    "rerank_dot_scores",
    "duplicate_postings_examined",
    "ambiguous_queries",
    "value_visits",
    "wrong_routed_address",
    "repeated_value_visits",
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=PANELS)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rows", type=Path)
    args = ap.parse_args()
    seed, n, k = PANELS[args.panel]
    fit = np.random.default_rng(MODEL_SEED)
    permutation = fit.permutation(WIDTH)
    orientation = signs(fit.standard_normal(WIDTH))
    weight = fit_alignment(fit, WIDTH, permutation, orientation, 250, 32)
    certificate = uniform_alignment(weight, permutation, orientation)
    rows = [
        trial(
            np.random.default_rng(np.random.SeedSequence([seed, i])),
            k,
            permutation,
            orientation,
            weight,
            i == 0,
        )
        for i in range(n)
    ]
    correct, counts = map(np.stack, zip(*rows))
    cost = counts[:, :4].sum(axis=1)
    success = correct & (counts[:, 6] <= VALUE_CAP) & (cost <= KEY_CAP)
    hits = success.sum(axis=0)
    tail = 0.05 / 4
    lo = [beta.ppf(tail, s, n - s + 1) if s else 0 for s in hits]
    hi = [beta.ppf(1 - tail, s + 1, n - s) if s < n else 1 for s in hits]
    if args.rows:
        with args.rows.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(("document", "facts", "all_correct", *COUNTS))
            for i in range(n):
                for j in range(k):
                    out.writerow((i, j + 1, int(correct[i, j]), *counts[i, :, j]))
    summary = dict(
        panel=args.panel,
        test_seed=seed,
        documents=n,
        max_facts=k,
        alignment=certificate,
        model_seed=MODEL_SEED,
        key_cap=KEY_CAP,
        value_cap=VALUE_CAP,
        one_sided_threshold_tail=tail,
        index_bytes=81924,
        shared_packed_values_bytes=33792,
        key_operations="sum first four counters",
        bounded_grid_lower=max([0] + [j + 1 for j, x in enumerate(lo) if x >= 0.95]),
        bounded_grid_upper=min([k] + [j for j, x in enumerate(hi) if x < 0.95]),
        upper_end_censored=not any(x < 0.95 for x in hi),
        success=hits.tolist(),
        correct_ignoring_caps=correct.sum(axis=0).tolist(),
        mean_key_ops=cost.mean(axis=0).tolist(),
        max_key_ops=cost.max(axis=0).tolist(),
        counters={
            name: counts[:, j].mean(axis=0).tolist() for j, name in enumerate(COUNTS)
        },
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
