#!/usr/bin/env python3
"""Matched synthetic post-query navigation and evidence readout using NumPy.

Learn one bilinear address alignment from independent single-hop examples.
Freeze it and compare dense reads, compressed memories and public hash indexes.
The same head is used on every hop. Each test query asks for the parity of
the payload bits at several endpoints. Signs re-encode each intermediate
pointer. All identifiers, graph edges and payloads are freshly sampled.

Use OPENBLAS_NUM_THREADS=1 for predictable CPU usage. Output has one row
per independent document, route, and path length; no model files are needed.
"""
import argparse
import csv
import sys
from itertools import combinations
from dataclasses import dataclass

import numpy as np


def signs(array):
    return np.where(array >= 0, np.float32(1), np.float32(-1))


def fit_alignment(rng, width, permutation, orientation, steps, train_length):
    """Fit q W k / sqrt(d) with cross-entropy and Adam on fresh address sets."""
    weight = np.zeros((width, width), dtype=np.float32)
    first = np.zeros_like(weight)
    second = np.zeros_like(weight)
    batch = 32
    for step in range(1, steps + 1):
        keys = signs(rng.standard_normal((batch, train_length, width), dtype=np.float32))
        targets = rng.integers(train_length, size=batch)
        query = keys[np.arange(batch), targets][:, permutation] * orientation
        logits = np.einsum("bd,bnd->bn", query @ weight, keys) / np.sqrt(width)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(batch), targets] -= 1
        gradient = query.T @ np.einsum("bn,bnd->bd", probabilities, keys) / (batch * np.sqrt(width))
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        weight -= 0.03 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return weight


@dataclass
class Document:
    keys: np.ndarray
    addresses: np.ndarray
    edges: np.ndarray
    payload: np.ndarray

    @staticmethod
    def sample(rng, length, width, permutation, orientation):
        ids = rng.choice(1 << width, length, replace=False)
        keys = (2 * ((ids[:, None] >> np.arange(width)) & 1) - 1).astype(np.float32)
        return Document(keys, keys[:, permutation] * orientation, rng.permutation(length),
                        signs(rng.standard_normal(length, dtype=np.float32)))


class Reader:
    """The hash index uses public keys only. The linear reader stores only a summary."""

    def __init__(self, name, doc, weight, bucket_target, radius):
        self.name = name
        self.weight = weight
        self.width = weight.shape[0]
        values = np.column_stack((doc.addresses[doc.edges], doc.payload))
        self.length = len(values)
        self.raw_rows = 0
        self.scored_rows = 0
        self.radius = radius
        if name in {"linear", "least squares"}:
            self.summary = doc.keys.T @ values
            if name == "least squares":
                gram = doc.keys.T @ doc.keys
                gram.flat[::self.width + 1] += 1e-4
                self.summary = np.linalg.solve(gram, self.summary)
            return
        self.keys = doc.keys
        self.values = values
        if name != "dense softmax":
            bits = max(0, (self.length // bucket_target).bit_length() - 1)
            self.hash_powers = 1 << np.arange(bits)
            buckets = self.bucket(doc.keys)
            self.index = {bucket: np.flatnonzero(buckets == bucket) for bucket in np.unique(buckets)}
            self.neighbors = [sum(1 << i for i in coords)
                              for size in range(1, min(radius, bits) + 1)
                              for coords in combinations(range(bits), size)]

    def bucket(self, keys):
        return (keys[:, :len(self.hash_powers)] > 0) @ self.hash_powers

    def read(self, query):
        aligned = query @ self.weight
        if self.name in {"linear", "least squares"}:
            key = signs(aligned) if self.name == "least squares" else aligned
            return signs(key @ self.summary), None
        if self.name == "dense softmax":
            self.raw_rows += len(query) * self.length
            self.scored_rows += len(query) * self.length
            return self.softmax(aligned, self.keys, self.values), [range(self.length)] * len(query)

        predictions = np.ones((len(query), self.width + 1), dtype=np.float32)
        buckets = self.bucket(aligned)
        supports = [None] * len(query)
        for bucket in np.unique(buckets):
            batch = np.flatnonzero(buckets == bucket)
            base = self.index.get(bucket, np.empty(0, dtype=int))
            if self.name == "indexed softmax" or not self.neighbors:
                self.apply_rows(aligned, batch, base, predictions, supports)
                continue
            # Stop on a nearby public key. Only unresolved queries expand the hash radius.
            close = np.zeros(len(batch), dtype=bool)
            if len(base):
                matches = signs(aligned[batch]) @ self.keys[base].T
                self.scored_rows += len(batch) * len(base)
                close = matches.max(axis=1) >= self.width - 2 * self.radius
            self.apply_rows(aligned, batch[close], base, predictions, supports)
            if np.any(~close):
                expanded = [base] + [self.index[bucket ^ delta] for delta in self.neighbors
                                     if (bucket ^ delta) in self.index]
                self.apply_rows(aligned, batch[~close], np.concatenate(expanded),
                                predictions, supports)
        return predictions, supports

    def apply_rows(self, aligned, batch, rows, predictions, supports):
        if len(rows) and len(batch):
            self.raw_rows += len(batch) * len(rows)
            self.scored_rows += len(batch) * len(rows)
            predictions[batch] = self.softmax(aligned[batch], self.keys[rows], self.values[rows])
        for j in batch:
            supports[j] = rows

    def softmax(self, aligned, keys, values):
        logits = aligned @ keys.T / np.sqrt(self.width)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        return signs(weights @ values)


def covered_fraction(supports, endpoints, facts):
    """All k opaque payloads must occur in the union of the terminal value rows."""
    if supports is None:
        return ""  # The linear reader can use payloads through its cached summary.
    if isinstance(supports[0], range):
        return 1.0  # Dense softmax always includes the complete context.
    successes = 0
    for offset in range(0, len(endpoints), facts):
        merged = set().union(*supports[offset:offset + facts])
        successes += all(int(i) in merged for i in endpoints[offset:offset + facts])
    return successes / (len(endpoints) // facts)


def evaluate(reader, doc, starts, initial, depths):
    query_count, facts = starts.shape
    current = initial
    endpoints = starts.ravel()
    for hop in range(max(depths) + 1):
        # Each read returns both the pointer and the payload from the same values.
        output, supports = reader.read(current)
        if hop in depths:
            labels = doc.payload[endpoints].reshape(query_count, facts)
            predicted = output[:, -1].reshape(query_count, facts)
            correct = predicted == labels
            value_cost = reader.raw_rows / query_count
            key_cost = reader.scored_rows / query_count
            coverage = covered_fraction(supports, endpoints, facts)
            # Give away exactly the same clean terminal addresses for the matched control.
            old_counts = (reader.raw_rows, reader.scored_rows)
            oracle, _ = reader.read(doc.addresses[endpoints])
            oracle = oracle[:, -1].reshape(query_count, facts)
            reader.raw_rows, reader.scored_rows = old_counts
            yield (hop, np.mean(np.all(current == doc.addresses[endpoints], axis=1)),
                   np.mean(correct), np.mean(correct.all(axis=1)),
                   np.mean(np.prod(predicted, axis=1) == np.prod(labels, axis=1)),
                   np.mean(np.prod(oracle, axis=1) == np.prod(labels, axis=1)), coverage,
                   value_cost, key_cost)
        current = output[:, :-1]
        endpoints = doc.edges[endpoints]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 512, 2048])
    parser.add_argument("--depths", nargs="+", type=int, default=[0, 1, 3, 7])
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--facts", type=int, default=4)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--train-length", type=int, default=32)
    parser.add_argument("--bucket-target", type=int, default=8)
    parser.add_argument("--flips", type=int, default=0,
                        help="distinct random sign flips in each starting address")
    parser.add_argument("--radius", type=int, default=1,
                        help="public-key distance at which the expanding index accepts a bucket")
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args()
    if not (1 <= args.width <= 62 and min(args.lengths) >= args.facts >= 1
            and max(args.lengths) <= 1 << args.width and min(args.depths) >= 0
            and 0 <= args.flips <= args.width and 0 <= args.radius <= args.width
            and min(args.queries, args.documents, args.bucket_target, args.train_length, args.steps) >= 1):
        parser.error("lengths, widths, sampling counts, and depths must fit the binary address space")
    fit_rng = np.random.default_rng(args.seed)
    permutation = fit_rng.permutation(args.width)
    orientation = signs(fit_rng.standard_normal(args.width))
    weight = fit_alignment(fit_rng, args.width, permutation, orientation, args.steps, args.train_length)
    writer = csv.writer(sys.stdout)
    writer.writerow(("seed", "length", "document", "flips", "facts", "reader", "hops", "exact_address_code",
                     "bit", "all_bits", "xor", "oracle_xor", "terminal_rows_cover_all_evidence",
                     "value_rows_per_question", "key_scores_per_question"))
    for length in args.lengths:
        for index in range(args.documents):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, length, index, 1]))
            doc = Document.sample(rng, length, args.width, permutation, orientation)
            starts = np.array([rng.choice(length, args.facts, replace=False) for _ in range(args.queries)])
            initial = doc.addresses[starts.ravel()].copy()
            if args.flips:
                for address in initial:
                    address[rng.choice(args.width, args.flips, replace=False)] *= -1
            for name in ("dense softmax", "linear", "least squares", "indexed softmax", "expanding index"):
                reader = Reader(name, doc, weight, args.bucket_target, args.radius)
                for row in evaluate(reader, doc, starts, initial, set(args.depths)):
                    writer.writerow((args.seed, length, index, args.flips, args.facts, name, *row))


if __name__ == "__main__":
    main()
