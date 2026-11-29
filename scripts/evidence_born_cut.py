"""Measure a lower bound on Born cut dimension for a pretrained decoder.

Usage:
    OPENBLAS_NUM_THREADS=1 python evidence_born_cut.py DECODER_CHECKOUT TEXT_CHECKOUT

The first checkout is https://github.com/batuhne/transformer-from-scratch
and the second is https://github.com/karpathy/char-rnn. Use the commits
listed below. The experiment requires NumPy and does not train a model.
"""

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


DECODER = "d72624da3b5f858c59a7dc688d0550dbd0de660e"
SHAKESPEARE = "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e"
CHECKPOINT_SHA = "b08154344eb69df2b743ddc466a15a9a9ff5028f651e4c218b4f0f4f3aa0fd71"
TRAINING_SHA = "65e6c4d1835f806e4ebf62f7bd06820b4ff646abc0c73ad0037ac7ee6f7d54f7"
TEXT_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def check_revision(root, expected):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
    if head.strip() != expected:
        raise ValueError(f"Use commit {expected} in {root}")


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected contents at {path}")


def contexts(text, supplied, vocab):
    selected = {}
    for end in range(len(text) - 200_000, len(text), 37):
        prompt = text[end - 27 : end]
        if prompt in supplied or not all(c in vocab.char_to_idx for c in prompt):
            continue
        selected.setdefault(prompt, end)
        if len(selected) == 4096:
            return np.stack([vocab.encode(t) for t in selected])
    raise ValueError("The pinned corpus should supply 4096 distinct encodable prompts.")


def probability_maxima(ids, probabilities):
    labels, index = np.unique(ids.ravel(), return_inverse=True)
    maximum = np.zeros(len(labels))
    np.maximum.at(maximum, index, probabilities.ravel())
    return labels, maximum


def beam_levels(model, tokens, width, steps):
    n, context = tokens.shape
    alphabet = model.vocab_size
    logits, cache = model.forward_step(tokens, model.init_caches(), position=0)
    probability = np.ones((n, 1))
    label = np.zeros((n, 1), dtype=np.int64)
    for horizon in range(1, steps + 1):
        prev_width = probability.shape[1]
        last = logits[:, -1, :]
        weights = np.exp(last - last.max(axis=1, keepdims=True))
        conditional = (weights / weights.sum(axis=1, keepdims=True)).reshape(n, prev_width, alphabet)
        child_prob = (probability[:, :, None] * conditional).reshape(n, -1)
        child_id = (label[:, :, None] * alphabet + np.arange(alphabet)).reshape(n, -1)
        yield child_id, child_prob
        if horizon == steps:
            break
        selected = np.argsort(-child_prob, axis=1, kind="stable")[:, :width]
        parent, token = np.divmod(selected, alphabet)
        # Keep the cached keys and values of each selected path. Prompt
        # histories remain separate, including when a prefix has several children.
        parent = (np.arange(n)[:, None] * prev_width + parent).ravel()
        cache = [{name: values[parent] for name, values in layer.items()} for layer in cache]
        logits, cache = model.forward_step(token.reshape(-1, 1), cache, position=context + horizon - 1)
        probability = np.take_along_axis(child_prob, selected, axis=1)
        label = np.take_along_axis(child_id, selected, axis=1)


def cylinder_bound(levels, alphabet):
    labels, lower = levels[-1]
    for shorter, previous in reversed(levels[:-1]):
        parents, index = np.unique(labels // alphabet, return_inverse=True)
        children = np.bincount(index, weights=lower)
        where = np.searchsorted(shorter, parents)
        if not np.array_equal(shorter[where], parents):
            raise ValueError("Missing evaluated prefix.")
        # Either represent a disjoint cylinder by its best observed prefix
        # probability, or subdivide it into its children. Both are lower bounds.
        lower = previous.copy()
        lower[where] = np.maximum(lower[where], children)
        labels = shorter
    return float(lower.sum())


def greedy_panels(labels, probabilities, tolerances):
    """Select a panel of prompts giving a witness for uniform conditional TV error.

    Distinct strings in each row are disjoint events. Omitted probabilities
    contribute zero to the witness. Lazy greedy uses diminishing marginal gains,
    and every selected panel gives a valid lower bound independent of optimality.
    """
    _, columns = np.unique(labels, return_inverse=True)
    columns = columns.reshape(labels.shape)
    best = np.zeros(int(columns.max()) + 1)
    heap = [(-float(p.sum()), i) for i, p in enumerate(probabilities)]
    heapq.heapify(heap)
    frontier = [(0, 0.0)]
    order = []
    while heap:
        _, row = heapq.heappop(heap)
        gain = float(np.maximum(0.0, probabilities[row] - best[columns[row]]).sum())
        if gain <= min(tolerances) and (not heap or -heap[0][0] <= min(tolerances)):
            break
        if heap and gain < -heap[0][0]:
            heapq.heappush(heap, (-gain, row))
            continue
        order.append(row)
        best[columns[row]] = np.maximum(best[columns[row]], probabilities[row])
        frontier.append((len(frontier), float(best.sum())))
    panels = []
    for delta in tolerances:
        k, _ = max(frontier, key=lambda point: point[1] - delta * point[0])
        panels.append(order[:k])
    return panels


def robust_bonds(sparse, alphabet, tolerances, horizons):
    """Certify the best retained cylinder witness on several greedily selected panels."""
    arrays = []
    for h in range(1, max(horizons) + 1):
        ids, mass = zip(*sparse[h])
        arrays.append((np.concatenate(ids), np.concatenate(mass)))
    panels = []
    for h in horizons:
        panels.extend(greedy_panels(*arrays[h - 1], tolerances))
    panels = sorted({tuple(p) for p in panels if p})
    results = {h: [] for h in horizons}
    for panel in panels:
        positions = np.asarray(panel)
        levels = [probability_maxima(ids[positions], mass[positions]) for ids, mass in arrays]
        for h in horizons:
            results[h].append((len(panel), cylinder_bound(levels[:h], alphabet)))
    report = {}
    for h, examples in results.items():
        report[h] = []
        for delta in tolerances:
            k, score = max(examples, key=lambda e: e[1] - delta * e[0])
            lower = score - k * delta
            report[h].append({"conditional_tv": delta, "selected_prompts": k, "witness_mass": score,
                              "dimension_lower": lower, "necessary_bond": math.ceil(lower)})
    return report


def measure(model, tokens, width=8, steps=6, batch_size=32, tolerances=(), kept_per_row=64):
    chunks = [[] for _ in range(steps)]
    sparse = {h: [] for h in range(1, steps + 1)}
    for start in range(0, len(tokens), batch_size):
        for level, (ids, mass) in enumerate(beam_levels(model, tokens[start : start + batch_size], width, steps)):
            chunks[level].append(probability_maxima(ids, mass))
            if tolerances:
                take = min(kept_per_row, ids.shape[1])
                order = np.argsort(-mass, axis=1, kind="stable")[:, :take]
                sparse[level + 1].append((np.take_along_axis(ids, order, axis=1),
                                          np.take_along_axis(mass, order, axis=1)))
    levels = []
    report = []
    for horizon, partial in enumerate(chunks, start=1):
        labels = np.concatenate([item[0] for item in partial])
        probabilities = np.concatenate([item[1] for item in partial])
        level = probability_maxima(labels, probabilities)
        levels.append(level)
        if horizon in (1, 3, 6):
            score = cylinder_bound(levels, model.vocab_size)
            report.append({"output_chars": horizon, "full_string_mass_lower": float(level[1].sum()),
                           "prefix_cylinder_mass_lower": score, "necessary_bond": math.ceil(score)})
    if tolerances:
        robust = robust_bonds(sparse, model.vocab_size, tolerances, [r["output_chars"] for r in report])
        for r in report:
            r["tv_witnesses"] = robust[r["output_chars"]]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("text", type=Path)
    parser.add_argument("--tv", nargs="+", type=float, help="certify bond under these uniform TV tolerances")
    args = parser.parse_args()
    if args.tv and any(not 0 < delta < 1 for delta in args.tv):
        parser.error("each total-variation tolerance must be strictly between zero and one")
    decoder = args.decoder.resolve()
    text = args.text.resolve()
    check_revision(decoder, DECODER)
    check_revision(text, SHAKESPEARE)
    checkpoint = decoder / "checkpoints" / "shakespeare_char.npz"
    supplied = decoder / "data" / "input.txt"
    external = text / "data" / "tinyshakespeare" / "input.txt"
    check_file(checkpoint, CHECKPOINT_SHA)
    check_file(supplied, TRAINING_SHA)
    check_file(external, TEXT_SHA)
    sys.path.insert(0, str(decoder / "src"))
    from transformer import load_pretrained

    model, vocab = load_pretrained(checkpoint)
    model.set_training(False)
    tokens = contexts(external.read_text(encoding="utf-8"), supplied.read_text(encoding="utf-8"), vocab)
    print(json.dumps({"decoder_revision": DECODER, "text_revision": SHAKESPEARE,
                      "checkpoint_sha256": CHECKPOINT_SHA, "corpus_sha256": TEXT_SHA,
                      "distinct_prompts": len(tokens), "context_chars": tokens.shape[1], "beam_width": 8,
                      "records": measure(model, tokens, tolerances=args.tv)}, indent=2))


if __name__ == "__main__":
    main()
