#!/usr/bin/env python3
"""Lower-bound unlogged payload information from independent random-tag copy trials.

CSV columns are all_correct (0/1) and unread_bits, the number of requested,
independent binary tags absent from every logged read. --max-bits is fixed by
the experimental design. Draw one new input and query per row from the same fixed workload law.
The reported confidence bound uses exact binomial limits with simultaneous
coverage across thresholds. It is a lower bound on log2(number of states).
"""
import argparse
from collections import Counter
import csv
import math
import sys

from scipy.stats import beta


def estimate(trials, max_bits, alpha):
    if max_bits < 0 or not 0 < alpha < 1:
        raise ValueError("max_bits must be nonnegative and alpha must be strictly between 0 and 1")
    successes = Counter()
    size = 0
    for correct, unread in trials:
        if correct not in (0, 1) or not 0 <= unread <= max_bits:
            raise ValueError("invalid trial outcome or unread count outside the declared design")
        size += 1
        if correct:
            successes[unread] += 1
    if not size:
        raise ValueError("the audit needs at least one trial")
    log_terms = []
    effective_alpha = alpha / (max_bits + 1)
    count = 0
    for threshold in range(max_bits, -1, -1):
        count += successes[threshold]
        if count:
            lower = beta.ppf(effective_alpha, count, size - count + 1)
            if lower > 0:
                # 2^u = 1 + sum(t=1..u) 2^(t-1) for every integer u.
                coefficient = max(0, threshold - 1)
                log_terms.append(coefficient + math.log2(lower))
    if not log_terms:
        return size, 0.0
    scale = max(log_terms)
    bound = scale + math.log2(sum(2 ** (entry - scale) for entry in log_terms))
    return size, max(0.0, bound)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="trial log, or - for stdin")
    parser.add_argument("--max-bits", type=int, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    stream = sys.stdin if args.csv == "-" else open(args.csv, newline="", encoding="utf-8")
    try:
        reader = csv.DictReader(stream)
        trials = ((int(row["all_correct"]), int(row["unread_bits"])) for row in reader)
        size, minimum = estimate(trials, args.max_bits, args.alpha)
    finally:
        if stream is not sys.stdin:
            stream.close()
    print(f"{size} i.i.d. trials; {1 - args.alpha:.1%} confidence; "
          f"log2(state count) >= {minimum:.4f} bits")


if __name__ == "__main__":
    main()
