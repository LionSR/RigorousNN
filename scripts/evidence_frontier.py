#!/usr/bin/env python3
"""Solve finite post-query parity tasks exactly by exhaustive enumeration.

A state is a bit set of possible inputs. A one-bit encoder partitions the
uniform inputs into two states. The decoder sees that state and a mask, then
may probe raw input bits. Scores count correct input/query pairs. The default
four-bit problem covers all 32,768 encoders up to renaming their outputs.
"""
import argparse
from array import array
from fractions import Fraction
from itertools import combinations, product


def leaf_scores(n, true_inputs):
    """Best constant prediction, scored on each subset of possible contexts."""
    contexts = 1 << n
    return bytes(max((state & true_inputs).bit_count(),
                     state.bit_count() - (state & true_inputs).bit_count())
                 for state in range(1 << contexts))


def adaptive_step(previous, columns, universe):
    """Choose the next coordinate to maximize correct answers on each state."""
    best = bytearray(previous)
    for column in columns:
        other = universe ^ column
        for state in range(len(best)):
            probe = previous[state & column] + previous[state & other]
            if probe > best[state]:
                best[state] = probe
    return best


def fixed_scores(leaves, columns, r, universe):
    """Optimize a query- and summary-dependent but nonadaptive coordinate set."""
    best = bytearray(leaves)
    for indices in combinations(range(len(columns)), r):
        fibers = [universe]
        for index in indices:
            column = columns[index]
            fibers = [state & block for state in fibers
                      for block in (column, universe ^ column)]
        for state in range(len(best)):
            probe = sum(leaves[state & fiber] for fiber in fibers)
            if probe > best[state]:
                best[state] = probe
    return best


def solve(n):
    if not 1 <= n <= 4:
        raise ValueError("exhaustive enumeration supports one through four data bits")
    contexts = 1 << n
    universe = (1 << contexts) - 1
    columns = [sum(1 << x for x in range(contexts) if x >> i & 1) for i in range(n)]
    half = (universe + 1) // 2
    families = {
        "all": list(range(contexts)),
        "one fact": [q for q in range(contexts) if q.bit_count() == 1],
        "two facts": [q for q in range(contexts) if q.bit_count() == 2],
    }
    families = {name: masks for name, masks in families.items() if masks}
    scores = {(family, r, mode): array("H", [0]) * half
              for family, r, mode in product(families, range(n + 1), ("fixed", "adaptive"))}
    linear = []
    for q in range(contexts):
        positives = sum(1 << x for x in range(contexts) if (x & q).bit_count() % 2)
        linear.append(min(positives, universe ^ positives))
        leaves = leaf_scores(n, positives)
        adaptive = leaves
        for r in range(n + 1):
            if r:
                adaptive = adaptive_step(adaptive, columns, universe)
            if r < 2 or r == n:
                fixed = adaptive
            else:
                fixed = fixed_scores(leaves, columns, r, universe)
            for family, masks in families.items():
                if q not in masks:
                    continue
                for name, row in (("fixed", fixed), ("adaptive", adaptive)):
                    table = scores[family, r, name]
                    for state in range(half):
                        table[state] += row[state] + row[universe ^ state]
    for family, masks in families.items():
        total = len(masks) * contexts
        for r in range(n + 1):
            fixed = scores[family, r, "fixed"]
            adaptive = scores[family, r, "adaptive"]
            best = max(adaptive)
            witness = adaptive.index(best)
            yield (family, r, Fraction(max(adaptive[state] for state in linear), total),
                   Fraction(max(fixed), total), Fraction(best, total), hex(witness))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    print("queries,raw_reads,linear,arbitrary_fixed,arbitrary_adaptive,encoder_witness")
    for row in solve(args.bits):
        print(*row, sep=",")


if __name__ == "__main__":
    main()
