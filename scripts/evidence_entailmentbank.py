#!/usr/bin/env python3
"""Measure proof-leaf coverage on EntailmentBank with a question-blind payload cache.

Pass the official task_2 train.jsonl and evaluation jsonl, and the WorldTree
corpus JSON. Candidates are fact texts. The query ranks public texts only.
The diagnostic assigns each distinct text an independent hidden bit and asks
for the parity or the ordered bits of the published proof leaves. Exact
expectations come from integrating those hidden labels analytically.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import log1p
from pathlib import Path
import re
import sys


def normalize(text):
    return " ".join(text.lower().split())


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def annotated_records(path):
    """Score one published proof per question ID, in official file order."""
    seen = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        facts = {key: normalize(value) for key, value in row["meta"]["triples"].items()}
        leaves = {facts[key] for key in re.findall(r"\bsent\d+\b", row["proof"])}
        if not leaves:
            raise ValueError(f"empty proof leaf set in {row['id']}")
        yield row, set(facts.values()), leaves


def records(path):
    for row, candidates, leaves in annotated_records(path):
        yield row["id"], row["question"], row["hypothesis"], candidates, leaves


class BM25:
    """Robertson BM25 with positive IDF, k1=1.2, b=0.75 and unit query term weights."""

    def __init__(self, corpus):
        texts = sorted(corpus)
        self.texts = texts
        self.ids = {text: i for i, text in enumerate(texts)}
        counts = [Counter(words(fact)) for fact in texts]
        avg_length = sum(sum(terms.values()) for terms in counts) / len(counts)
        df = Counter(term for terms in counts for term in terms)
        self.postings = defaultdict(list)
        for i, terms in enumerate(counts):
            scale = 1.2 * (0.25 + 0.75 * sum(terms.values()) / avg_length)
            for term, tf in terms.items():
                idf = log1p((len(texts) - df[term] + 0.5) / (df[term] + 0.5))
                self.postings[term].append((i, idf * tf * 2.2 / (tf + scale)))

    def rank(self, query, allowed=None):
        scores = Counter()
        for token in sorted(set(words(query))):
            for i, weight in self.postings.get(token, ()):
                scores[i] += weight
        ids = range(len(self.texts)) if allowed is None else sorted(allowed)
        # Equal scores use alphabetical fact text, independent of the gold annotations.
        return sorted(ids, key=lambda i: -scores[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--cache", nargs="+", type=int, default=[0, 32, 128])
    parser.add_argument("--reads", nargs="+", type=int, default=[4, 8, 16, 32])
    args = parser.parse_args()
    if min(args.cache + args.reads) < 0:
        parser.error("budgets must be nonnegative")
    train = list(records(args.train))
    evaluation = list(records(args.eval))
    corpus = {normalize(text) for text in json.loads(Path(args.corpus).read_text()).values()}
    frequency = Counter()
    for _, _, _, _, leaves in train:
        frequency.update(leaves)
    # Include ALL official evaluation candidates, including distractors. This restores
    # locally edited text variants absent from the shared corpus, without using proofs.
    for _, _, _, candidates, _ in evaluation:
        corpus.update(candidates)
    ranker = BM25(corpus)
    order = sorted(corpus, key=lambda fact: (-frequency[fact], fact))
    caches = {m: {ranker.ids[text] for text in order[:m]} for m in args.cache}
    out = csv.writer(sys.stdout)
    out.writerow(("question", "pool", "candidates", "query", "cache_bits", "budget", "leaves",
                  "covered_leaves", "complete", "parity_ceiling", "copy_ceiling", "reads_used"))
    for key, question, hypothesis, candidates, leaves in evaluation:
        required = {ranker.ids[text] for text in leaves}
        for pool, allowed in (("official", {ranker.ids[text] for text in candidates}), ("pooled", None)):
            for query_label, query in (("question", question), ("hypothesis", hypothesis)):
                ranked = ranker.rank(query, allowed)
                for m, cache in caches.items():
                    available = [i for i in ranked if i not in cache][:max(args.reads)]
                    for budget in args.reads:
                        selected = available[:budget]
                        missing = len(required - cache - set(selected))
                        out.writerow((key, pool, len(ranked), query_label, m, budget, len(required),
                                      len(required) - missing, int(missing == 0), 1 if not missing else 0.5,
                                      2.0 ** -missing, len(selected)))


if __name__ == "__main__":
    main()
