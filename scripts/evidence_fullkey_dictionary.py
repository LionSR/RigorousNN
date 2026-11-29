"""Full 32-bit dictionary on the matched bandwidth trial and a preregistered independent panel.

Keep this script beside evidence_routes.py or set PYTHONPATH to its directory.
Every negative dictionary result contributes a logical lookup; every collision
and terminal empty slot contributes a separate physical open-address-table slot inspection.
"""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import beta

from evidence_routes import Document, fit_alignment, signs

WIDTH, LENGTH, HOPS, MODEL_SEED = 32, 8192, 3, 113
VALUE_CAP, KEY_CAP = 1500, 2400
POWERS = np.left_shift(np.uint32(1), np.arange(WIDTH, dtype=np.uint32))
PANELS = {"matched": (29711, 512, 32), "independent": (839317, 512, 96)}


def pack(vector):
    return (vector > 0).astype(np.uint32) @ POWERS


def uniform_alignment(weight, perm, orient):
    """Verify strict diagonal dominance on the exact binary fractions stored by the fit."""
    inverse = np.argsort(perm)
    margins = []
    column_mass = []
    for j, i in enumerate(inverse):
        column = [Fraction(float(x)) for x in weight[:, j]]
        total = sum(map(abs, column))
        margins.append(int(orient[i]) * column[i] - (total - abs(column[i])))
        column_mass.append(total)
    # A conservative forward dot-product bound, including a rounding allowance for every term.
    gamma = Fraction(32, 2**24 - 32)
    assert min(margins) > gamma * max(column_mass)
    return dict(
        minimum_exact_real_margin=float(min(margins)),
        maximum_ieee_float32_roundoff_bound=float(gamma * max(column_mass)),
    )


def hash32(words):
    """MurmurHash3's avalanche finalizer; uint32 multiplications wrap intentionally."""
    x = np.asarray(words, dtype=np.uint32).copy()
    x ^= x >> 16
    x *= np.uint32(0x85EBCA6B)
    x ^= x >> 13
    x *= np.uint32(0xC2B2AE35)
    return x ^ (x >> 16)


class OpenTable:
    def __init__(self, keys, factor):
        size = factor * len(keys)
        assert (size & (size - 1)) == 0 and len(keys) <= 65535
        self.mask = size - 1
        self.keys = np.zeros(size, dtype=np.uint32)
        self.row_plus_one = np.zeros(size, dtype=np.uint16)
        self.prefill_slots = 0
        for row, slot in enumerate((hash32(keys) & self.mask).tolist()):
            self.prefill_slots += 1
            while self.row_plus_one[slot]:
                slot = (slot + 1) & self.mask
                self.prefill_slots += 1
            self.keys[slot], self.row_plus_one[slot] = keys[row], row + 1

    def find(self, words):
        shape = words.shape
        words = words.ravel()
        slots = hash32(words) & self.mask
        probes = np.zeros(len(words), dtype=np.int32)
        result = np.full(len(words), -1, dtype=np.int32)
        live = np.arange(len(words))
        while len(live):
            loc = slots[live]
            linked = self.row_plus_one[loc]
            found = (linked != 0) & (self.keys[loc] == words[live])
            result[live[found]] = linked[found].astype(np.int32) - 1
            probes[live] += 1
            live = live[(~found) & (linked != 0)]
            slots[live] = (slots[live] + 1) & self.mask
        return result.reshape(shape), probes.reshape(shape)


def trial(rng, facts, perm, orient, weight, audit=False):
    doc = Document.sample(rng, LENGTH, WIDTH, perm, orient)
    starts = rng.choice(LENGTH, facts, replace=False)
    current = doc.addresses[starts].copy()
    for address in current:
        address[rng.choice(WIDTH, 1, replace=False)] *= -1
    true_rows = starts.copy()
    packed = pack(doc.keys)
    tables = [OpenTable(packed, factor) for factor in (2, 4)]
    if audit:
        reference = dict(zip(packed.tolist(), range(LENGTH)))
    visits = np.zeros(facts, dtype=int)
    lookups, negatives, scores = (visits.copy() for _ in range(3))
    rerank_scores = visits.copy()
    slots = np.zeros((2, facts), dtype=int)
    paths = []
    ambiguous, early_exact, empty, wrong_address = (visits.copy() for _ in range(4))
    for hop in range(HOPS + 1):
        aligned = current @ weight
        words = pack(aligned)
        exact, probe0 = tables[0].find(words)
        exact_other, probe1 = tables[1].find(words)
        np.testing.assert_array_equal(exact, exact_other)
        if audit:
            assert [reference.get(int(w), -1) for w in words] == exact.tolist()
        slots += np.stack([probe0, probe1])
        lookups += 1
        missing = np.flatnonzero(exact < 0)
        negatives[missing] += 1
        chosen = exact.copy()
        if hop == 0:
            early_exact += exact >= 0
        if len(missing):
            neighbors = words[missing, None] ^ POWERS
            candidate, probe0 = tables[0].find(neighbors)
            candidate_other, probe1 = tables[1].find(neighbors)
            np.testing.assert_array_equal(candidate, candidate_other)
            if audit:
                assert [
                    reference.get(int(w), -1) for w in neighbors.ravel()
                ] == candidate.ravel().tolist()
            slots[:, missing] += np.stack([probe0.sum(axis=1), probe1.sum(axis=1)])
            lookups[missing] += WIDTH
            counts = (candidate >= 0).sum(axis=1)
            negatives[missing] += WIDTH - counts
            scores[missing] += counts
            ambiguous[missing] += counts > 1
            empty[missing] += counts == 0
            # Choose a singleton directly. Only genuinely ambiguous matches need a dot-product rerank.
            rerank_scores[missing] += np.where(counts > 1, counts, 0)
            ii, jj = np.nonzero((candidate >= 0) & (counts[:, None] > 1))
            bits = (neighbors[ii, jj, None] & POWERS) != 0
            bipolar = np.where(bits, np.float32(1), np.float32(-1))
            strength = np.full(candidate.shape, -np.inf, dtype=np.float32)
            strength[ii, jj] = np.einsum("nd,nd->n", aligned[missing[ii]], bipolar)
            best = np.where(
                counts > 1,
                np.argmax(strength, axis=1),
                np.argmax(candidate >= 0, axis=1),
            )
            chosen[missing] = candidate[np.arange(len(missing)), best]
        valid = chosen >= 0
        visits += valid
        paths.append(chosen)
        wrong_address += chosen != true_rows
        # An unresolved address uses the fixed all-ones fallback from the original indexed reader.
        predicted = np.ones(facts, dtype=np.float32)
        predicted[valid] = doc.payload[chosen[valid]]
        current = np.ones((facts, WIDTH), dtype=np.float32)
        current[valid] = doc.addresses[doc.edges[chosen[valid]]]
        if hop < HOPS:
            true_rows = doc.edges[true_rows]
    correct = np.logical_and.accumulate(predicted == doc.payload[true_rows])
    paths = np.stack(paths, axis=1)
    distinct = np.array(
        [len(set(x for x in paths[:k].ravel() if x >= 0)) for k in range(1, facts + 1)]
    )
    metrics = np.stack(
        [
            visits,
            lookups,
            negatives,
            scores,
            *slots,
            ambiguous,
            early_exact,
            empty,
            wrong_address,
        ]
    ).cumsum(axis=1)
    metrics = np.vstack(
        [metrics, distinct, metrics[0] - distinct, rerank_scores.cumsum()]
    )
    return correct, metrics, [t.prefill_slots for t in tables]


NAMES = (
    "value_visits",
    "dictionary_lookups",
    "negative_lookups",
    "scores_if_all_candidates_scored",
    "slots_50pct",
    "slots_25pct",
    "ambiguous_after_miss",
    "initial_exact_hit_after_noise",
    "empty_after_radius1",
    "incorrect_routed_addresses",
    "distinct_value_rows",
    "repeated_value_visits",
    "actual_rerank_dot_scores",
)


def report(correct, metrics, arithmetic_index, score_index):
    n, facts = correct.shape
    key_ops = metrics[:, arithmetic_index] + metrics[:, score_index]
    allowed = correct & (metrics[:, 0] <= VALUE_CAP) & (key_ops <= KEY_CAP)
    suc = allowed.sum(axis=0)
    # Three index counters × two score policies × two panels × two tails per frontier.
    tail = 0.05 / 24
    lows = np.array([beta.ppf(tail, s, n - s + 1) if s else 0 for s in suc])
    highs = np.array([beta.ppf(1 - tail, s + 1, n - s) if s < n else 1 for s in suc])
    return dict(
        success=suc.tolist(),
        mean_key_ops=key_ops.mean(axis=0).tolist(),
        max_key_ops=key_ops.max(axis=0).tolist(),
        bounded_grid_lower=max([0] + (np.flatnonzero(lows >= 0.95) + 1).tolist()),
        bounded_grid_upper=min([facts] + np.flatnonzero(highs < 0.95).tolist()),
        upper_end_censored=not bool(np.any(highs < 0.95)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=Path)
    args = parser.parse_args()
    seed, count, facts = PANELS[args.panel]
    fit = np.random.default_rng(MODEL_SEED)
    perm = fit.permutation(WIDTH)
    orient = signs(fit.standard_normal(WIDTH))
    weight = fit_alignment(fit, WIDTH, perm, orient, 250, 32)
    alignment = uniform_alignment(weight, perm, orient)
    results = [
        trial(
            np.random.default_rng(np.random.SeedSequence([seed, i])),
            facts,
            perm,
            orient,
            weight,
            i == 0,
        )
        for i in range(count)
    ]
    correct, metrics, prefill = map(np.stack, zip(*results))
    if args.rows:
        with args.rows.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["document", "facts", "all_correct", *NAMES])
            for i in range(count):
                for k in range(facts):
                    writer.writerow((i, k + 1, int(correct[i, k]), *metrics[i, :, k]))
    summary = dict(
        panel=args.panel,
        test_seed=seed,
        model_seed=MODEL_SEED,
        documents=count,
        max_facts=facts,
        value_cap=VALUE_CAP,
        key_cap=KEY_CAP,
        learned_address_width=WIDTH,
        alignment=alignment,
        one_sided_threshold_tail=0.05 / 24,
        storage_index_bytes_50pct_and_25pct=[2 * LENGTH * 6, 4 * LENGTH * 6],
        shared_packed_pointer_and_payload_bytes=LENGTH * (WIDTH + 1) // 8,
        shared_float32_value_bytes=LENGTH * (WIDTH + 1) * 4,
        shared_alignment_bytes=weight.nbytes,
        exact_frontier_logical_convention={
            "direct_singleton_k66_lower_success": 1
            - 66 * WIDTH * (LENGTH - 1) / (2**WIDTH - 1),
            "direct_singleton_k67_upper_success": 67 * (LENGTH - 1) / (2**WIDTH - 1),
            "score_singleton_k64_lower_success": 1
            - 64 * WIDTH * (LENGTH - 1) / (2**WIDTH - 1),
            "score_singleton_k65_upper_success": 65 * (LENGTH - 1) / (2**WIDTH - 1),
        },
        mean_prefill_slots_50pct_and_25pct=prefill.mean(axis=0).tolist(),
        correct_ignoring_caps=correct.sum(axis=0).tolist(),
        aggregate={
            name: dict(
                mean=metrics[:, i].mean(axis=0).tolist(),
                max=metrics[:, i].max(axis=0).tolist(),
            )
            for i, name in enumerate(NAMES)
        },
        conventions={
            name + "_" + policy: report(correct, metrics, ind, score_ind)
            for name, ind in [
                ("logical_lookups", 1),
                ("slots_50pct", 4),
                ("slots_25pct", 5),
            ]
            for policy, score_ind in [("direct_singleton", 12), ("score_singleton", 3)]
        },
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
