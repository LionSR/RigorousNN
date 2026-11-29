"""Exact stratified, paired story-bootstrap intervals on this eight-story test set."""

import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


def resampling(stories):
    groups = {}
    for i, s in enumerate(stories):
        groups.setdefault(s["book"], []).append(i)
    if sorted(len(v) for v in groups.values()) != [4, 4]:
        raise ValueError("expected two books with four test stories each")
    options = []
    for indices in groups.values():
        choices = []
        for comb in itertools.combinations_with_replacement(indices, 4):
            counts = np.bincount(comb, minlength=len(stories))
            multiplicity = 24 // math.prod(math.factorial(int(c)) for c in counts)
            choices.append((counts, multiplicity))
        options.append(choices)
    return [(a + b, m * n) for (a, m), (b, n) in itertools.product(*options)]


def compare(stories, reference, proposed):
    samples = resampling(stories)
    out = {}
    for metric in ["squared_head_error", "squared_output_error"]:
        a = np.array([s["methods"][reference][metric] for s in stories])
        b = np.array([s["methods"][proposed][metric] for s in stories])
        stat = lambda weights: float(100 * (1 - np.sqrt(np.dot(weights, b) / np.dot(weights, a))))
        vals = sorted((stat(count), multiplicity) for count, multiplicity in samples)
        total = sum(m for x, m in vals)

        def quantile(level):
            mass = 0
            for x, m in vals:
                mass += m
                if mass >= level * total:
                    return x

        out[metric] = dict(
            relative_rmse_reduction_percent=stat(np.ones(len(stories))),
            stratified_paired_bootstrap_95_percent=[quantile(0.025), quantile(0.975)],
            stories_better=int((b < a).sum()),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    for arg in ("head", "group", "output"):
        ap.add_argument("--" + arg, type=Path, required=True)
    a = ap.parse_args()
    head = json.loads(a.head.read_text())
    group = json.loads(a.group.read_text())
    out = {"per_head_raw4_to_hybrid": compare(head["stories"], "raw4", "hybrid2plus2")}
    for x, y in [
        ("raw_joint", "pca_shared_union"),
        ("raw_joint", "half_shared_group"),
        ("pca_shared_greedy", "half_shared_group"),
    ]:
        out[x + "_to_" + y] = compare(group["stories"], x, y)
    a.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
