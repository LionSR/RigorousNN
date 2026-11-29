"""Score native next-token distributions after changing only the first layer's prefix readout."""

import argparse
import json
from pathlib import Path

import numpy as np


def log_probabilities(path, positions):
    data = np.fromfile(path, dtype="<f4").reshape(positions, -1).astype(np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"nonfinite logits in {path}")
    data -= data.max(axis=1, keepdims=True)
    return data - np.log(np.exp(data).sum(axis=1, keepdims=True))


def score(story, panel, predictions, prefix, additional=None):
    tokens = np.fromfile(panel / (story + ".i32"), dtype="<i4")
    positions = len(tokens) - prefix
    folder = predictions / story
    paths = {p.stem: p for p in folder.glob("*.f32")}
    for comparison in additional or []:
        for path in (comparison / story).glob("*.f32"):
            if path.stem in paths:
                if path.read_bytes() != paths[path.stem].read_bytes():
                    raise ValueError(
                        f"shared branch disagrees between runs: {story}, {path.stem}"
                    )
            else:
                paths[path.stem] = path
    if set(paths) != {
        "dense",
        "zero",
        "raw4",
        "hybrid2plus2",
        "group_raw",
        "group_pca",
        "group_halves",
        "raw_mass_rescale",
        "raw_uniform_residual",
        "raw_sparse_softmax",
        "sample_32",
        "sample_128",
    }:
        raise ValueError(f"incomplete intervention grid for {story}")
    reference = log_probabilities(paths["dense"], positions)
    if paths["dense"].read_bytes() != paths["zero"].read_bytes():
        raise ValueError(
            f"a zero additive intervention changed native logits for {story}"
        )
    target = tokens[prefix + 1 :]
    if not (0 <= target.min() <= target.max() < reference.shape[1]):
        raise ValueError("target token is outside the vocabulary")
    methods = {}
    for name, path in paths.items():
        if name == "zero":
            continue
        p = log_probabilities(path, positions)
        nll = -p[np.arange(len(target)), target]
        divergence = (np.exp(reference) * (reference - p)).sum(axis=1)
        methods[name] = {
            "mean_next_token_nll": float(nll.mean()),
            "mean_kl_from_dense": float(divergence.mean()),
            "top1_agreements_with_dense": int(
                (reference.argmax(axis=1) == p.argmax(axis=1)).sum()
            ),
            "correct_next_token_argmax": int((p[:-1].argmax(axis=1) == target).sum()),
        }
    return {
        "story": story,
        "prefix": prefix,
        "distributions": positions,
        "scored_continuations": len(target),
        "vocabulary": reference.shape[1],
        "zero_replay_bitwise_equal": True,
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--logits", required=True, type=Path)
    parser.add_argument(
        "--additional-logits",
        type=Path,
        nargs="*",
        help="optional separately run controls with identical dense logits",
    )
    parser.add_argument("--prefix", default=4096, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.panel / "manifest.json").read_text())
    chosen = {}
    for doc in manifest:
        if doc["split"] == "evaluation":
            chosen.setdefault(doc["book"], doc["key"])
    stories = [
        score(key, args.panel, args.logits, args.prefix, args.additional_logits)
        for key in chosen.values()
    ]
    if len(stories) != 2 or any(s["distributions"] != 8 for s in stories):
        raise ValueError(
            "expected the first held-out story in each book and eight distributions per story"
        )
    summary = {}
    for method in stories[0]["methods"]:
        observed = [s["methods"][method] for s in stories]
        summary[method] = {
            k: (
                sum(o[k] for o in observed)
                if k in ("correct_next_token_argmax", "top1_agreements_with_dense")
                else sum(o[k] for o in observed) / len(stories)
            )
            for k in observed[0]
        }
    result = {
        "stories": stories,
        "summary": summary,
        "distributions": 16,
        "scored_continuations": 14,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
