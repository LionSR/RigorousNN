#!/usr/bin/env python3
"""Certify a whole-copy bandwidth under hard query-level value-row and key-score caps.

A frozen pointer reader sees one fresh document and one random ordered request
per independent trial. All prefix widths share that trial. A simultaneous
binomial interval protects selection of the width after looking at the results.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from evidence_routes import Document, Reader, fit_alignment, signs


METHODS = ("indexed softmax", "expanding index")


def trial(rng, length, facts, flips, hops, permutation, orientation, weight):
    width = len(permutation)
    doc = Document.sample(rng, length, width, permutation, orientation)
    starts = rng.choice(length, facts, replace=False)
    initial = doc.addresses[starts].copy()
    for address in initial:
        address[rng.choice(width, flips, replace=False)] *= -1
    endpoints = starts
    for _ in range(hops):
        endpoints = doc.edges[endpoints]
    for name in METHODS:
        reader = Reader(name, doc, weight, bucket_target=8, radius=1)
        all_correct = True
        for i, address in enumerate(initial):
            current = address[None, :]
            for _ in range(hops + 1):
                output, _ = reader.read(current)
                current = output[:, :-1]
            all_correct = all_correct and output[0, -1] == doc.payload[endpoints[i]]
            yield name, i + 1, bool(all_correct), reader.raw_rows, reader.scored_rows


def bounds(correct, n, tail):
    lower = float(beta.ppf(tail, correct, n - correct + 1)) if correct else 0.0
    upper = (
        float(beta.ppf(1.0 - tail, correct + 1, n - correct)) if correct < n else 1.0
    )
    return lower, upper


def report(counts, args):
    comparisons = len(METHODS) * args.facts
    tail = args.alpha / (2 * comparisons)
    report = {}
    for method, hits in zip(METHODS, counts, strict=True):
        estimates = []
        for k, successes in enumerate(hits, 1):
            lo, hi = bounds(int(successes), args.documents, tail)
            estimates.append(
                dict(
                    facts=k,
                    successful_documents=int(successes),
                    accuracy=float(successes / args.documents),
                    lower=lo,
                    upper=hi,
                )
            )
        if np.any(np.diff(hits) > 0):
            raise ValueError(
                "a wider nested request cannot restore violated caps or an incorrect bit"
            )
        achieved = max(
            [0] + [r["facts"] for r in estimates if r["lower"] >= args.target]
        )
        excluded = next(
            (r["facts"] for r in estimates if r["upper"] < args.target), None
        )
        # The width frontier is a quantile of the maximum successful prefix.
        # If its lower endpoint overshoots the true frontier B, the lower test
        # must fail at B+1. An upper undershoot requires failure at B itself.
        # Thus only two tails per reader are needed for this threshold interval.
        threshold_tail = args.alpha / (2 * len(METHODS))
        local = [bounds(int(s), args.documents, threshold_tail) for s in hits]
        quantile_lower = max(
            [0] + [k for k, (lo, _) in enumerate(local, 1) if lo >= args.target]
        )
        first_too_wide = next(
            (k for k, (_, hi) in enumerate(local, 1) if hi < args.target), None
        )
        report[method] = {
            "bandwidth_interval_on_tested_widths": [
                quantile_lower,
                args.facts if first_too_wide is None else first_too_wide - 1,
            ],
            "upper_end_censored": first_too_wide is None,
            "certified_at_least_from_simultaneous_rate_bounds": achieved,
            "first_excluded_from_simultaneous_rate_bounds": excluded,
            "estimates": estimates,
        }
    return {
        "fixed_configuration": {
            k: v for k, v in vars(args).items() if k not in ("trials", "output")
        },
        "family_size": comparisons,
        "confidence": 1 - args.alpha,
        "readers": report,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--documents", type=int, default=512)
    ap.add_argument("--length", type=int, default=8192)
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--flips", type=int, default=1)
    ap.add_argument("--value-cap", type=int, default=1500)
    ap.add_argument("--score-cap", type=int, default=2400)
    ap.add_argument("--model-seed", type=int, default=113)
    ap.add_argument("--test-seed", type=int, default=29711)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    width = 32
    if not (
        1 <= args.facts <= args.length <= 2**width
        and args.documents > 0
        and args.hops >= 0
        and 0 <= args.flips <= width
        and min(args.value_cap, args.score_cap) >= 0
        and 0 < args.alpha < 1
        and 0 < args.target < 1
    ):
        ap.error("choose feasible document, request, resource and probability limits")
    fit = np.random.default_rng(args.model_seed)
    permutation = fit.permutation(width)
    orientation = signs(fit.standard_normal(width))
    weight = fit_alignment(fit, width, permutation, orientation, 250, 32)
    counts = np.zeros((len(METHODS), args.facts), dtype=int)
    with args.trials.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(
            (
                "document",
                "reader",
                "facts",
                "all_bits_correct",
                "value_rows",
                "key_scores",
                "success_under_caps",
            )
        )
        for i in range(args.documents):
            rng = np.random.default_rng(np.random.SeedSequence([args.test_seed, i]))
            for method, k, correct, values, keys in trial(
                rng,
                args.length,
                args.facts,
                args.flips,
                args.hops,
                permutation,
                orientation,
                weight,
            ):
                success = (
                    correct and values <= args.value_cap and keys <= args.score_cap
                )
                counts[METHODS.index(method), k - 1] += success
                writer.writerow(
                    (i, method, k, int(correct), values, keys, int(success))
                )
    args.output.write_text(
        json.dumps(report(counts, args), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
