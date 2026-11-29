#!/usr/bin/env python3
"""Generate eight-row evidence manifests from public metadata and frozen parameters.

Runtime uses Python's standard library and the repository's adjacent
evidence_entailmentbank.py. The evaluation JSONL needs just id, question
and meta.triples. Proof, answer and hypothesis fields are never accessed.
"""

import argparse
from collections import Counter, defaultdict
from heapq import nsmallest
from itertools import combinations
import json
from math import log1p
from pathlib import Path

from evidence_entailmentbank import BM25, annotated_records, normalize, words


# Candidate pool, frequency-prior weight, anchor count and neighbor bonus
# were selected on the development proofs before loading test labels.
DEVELOPMENT_CONFIG = {
    "official": {"base": ("base", 1.0, 0, 0.0), "cooccurrence": ("cooccurrence", 1.0, 5, 4.0)},
    "pooled": {"base": ("base", 0.3, 0, 0.0), "cooccurrence": ("cooccurrence", 0.3, 2, 4.0)},
}


def public_questions(path):
    seen = set()
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in seen:
            continue
        seen.add(key)
        candidates = {normalize(t) for t in row["meta"]["triples"].values()}
        result.append((key, row["question"], candidates))
    return result


def training_statistics(path):
    freq = Counter()
    pairs = defaultdict(Counter)
    for _, _, gold in annotated_records(path):
        freq.update(gold)
        for a, b in combinations(sorted(gold), 2):
            pairs[a][b] += 1
            pairs[b][a] += 1
    return freq, pairs


def retrieve(ids, lexical, prior, config, index, pairs, freq):
    _, lam, count, beta = config
    max_lexical = max(max((lexical.get(i, 0.0) for i in ids), default=0.0), 1e-8)
    scores = {i: lexical.get(i, 0.0) / max_lexical + lam * prior[i] for i in ids}
    initial = nsmallest(8, ids, key=lambda i: (-scores[i], i))
    if len(initial) != 8:
        raise ValueError("fewer than eight unique eligible facts")
    if beta == 0:
        return [index.texts[i] for i in initial]
    anchors = initial[:count]
    discount = sum(1 / (r + 1) for r in range(count))
    extra = defaultdict(float)
    for rank, a in enumerate(anchors, 1):
        anchor_text = index.texts[a]
        for target, observed in pairs[anchor_text].items():
            j = index.ids.get(target)
            if j in scores:
                extra[j] += (observed / (freq[anchor_text] + 4)) / (rank * discount)
    fixed = set(anchors)
    rest = nsmallest(
        8 - count, (i for i in ids if i not in fixed), key=lambda i: (-(scores[i] + beta * extra[i]), i)
    )
    return [index.texts[i] for i in anchors + rest]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval-public", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="override the development-selected parameters")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else DEVELOPMENT_CONFIG
    public = public_questions(args.eval_public)
    corpus = {normalize(t) for t in json.loads(args.corpus.read_text()).values()}
    for _, _, candidates in public:
        corpus.update(candidates)
    index = BM25(corpus)
    freq, pairs = training_statistics(args.train)
    peak = log1p(max(freq.values()))
    prior = [log1p(freq[t]) / peak for t in index.texts]
    manifest = {}
    for key, question, candidates in public:
        scores = defaultdict(float)
        for term in sorted(set(words(question))):
            for i, weight in index.postings.get(term, ()):
                scores[i] += weight
        manifest[key] = {}
        for pool, ids in (
            ("official", sorted(index.ids[t] for t in candidates)),
            ("pooled", range(len(index.texts))),
        ):
            manifest[key][pool] = {
                m: retrieve(ids, scores, prior, config[pool][m], index, pairs, freq)
                for m in ("base", "cooccurrence")
            }
    args.out.write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
