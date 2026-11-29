#!/usr/bin/env python3
"""Summarize paired frozen-reader outputs and validate balanced counterfactual controls."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import log2
from pathlib import Path
from statistics import mean


def read_csv(paths):
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)


def tag_scores(rows):
    pairs = defaultdict(dict)
    for row in rows:
        toggle = int(row["toggled"])
        pair = pairs[row["question"]]
        if toggle in pair:
            raise ValueError("duplicate tag trial")
        pair[toggle] = row
    counts = Counter()
    for pair in pairs.values():
        a, b = pair[0], pair[1]
        complete = int(a["complete"])
        if a["gold"] == b["gold"] or b["complete"] != a["complete"]:
            raise ValueError("counterfactual pair does not have opposite truths and equal coverage")
        if not complete and (a["prediction"] != b["prediction"] or a["input_tokens"] != b["input_tokens"]):
            raise ValueError("an invisible edit changed the observed result")
        correct = int(a["prediction"] == a["gold"]) + int(b["prediction"] == b["gold"])
        if correct != float(a["exact"]) + float(b["exact"]):
            raise ValueError("reported tag correctness disagrees with predicted answers")
        counts["correct"] += correct
        counts["visible"] += complete
        counts["visible_correct"] += correct * complete
        counts["right_change"] += correct == 2
        counts["wrong_change"] += correct == 0
    n = len(pairs)
    assert counts["correct"] == n + counts["right_change"] - counts["wrong_change"]
    return {"pairs": n, "both_targets_visible": counts["visible"],
            "correct_out_of_twice_pairs": counts["correct"],
            "accuracy": counts["correct"] / (2 * n),
            "accuracy_when_visible": (counts["visible_correct"] / (2 * counts["visible"])
                                      if counts["visible"] else None),
            "coverage_ceiling": (1 + counts["visible"] / n) / 2,
            "correct_changes": counts["right_change"], "reversed_changes": counts["wrong_change"]}


def science_scores(rows):
    if len({r["question"] for r in rows}) != len(rows):
        raise ValueError("duplicate science question")
    return {"questions": len(rows), "exact_matches": sum(int(float(r["exact"])) for r in rows),
            "mean_token_f1": mean(float(r["token_f1"]) for r in rows),
            "complete_proofs": sum(int(r["complete"]) for r in rows)}


def information_bits(pairs):
    """Mutual information under the uniform distribution on this finite set of trials."""
    counts = Counter(pairs)
    inputs = Counter(x for x, _ in pairs)
    outputs = Counter(y for _, y in pairs)
    n = len(pairs)
    return sum(v / n * log2(v * n / (inputs[x] * outputs[y])) for (x, y), v in counts.items())


def box_scores(rows):
    by_length = defaultdict(dict)
    for row in rows:
        key = row["document"], row["first_tag"], row["second_tag"]
        group = by_length[int(row["records"])].setdefault(key, {})
        if row["task"] in group:
            raise ValueError("duplicate box trial")
        group[row["task"]] = row
    results = {}
    for length, trials in sorted(by_length.items()):
        hits = Counter()
        pair_channel, split_channel, tokens = [], [], []
        per_doc = defaultdict(list)
        for (doc, a, b), group in trials.items():
            if set(group) != {"one", "second", "two", "pair"}:
                raise ValueError(f"incomplete task grid at length {length}")
            first = group["one"]["predicted"]
            second = group["second"]["predicted"]
            joint = group["pair"]["predicted"]
            aligned = "yes" if a == b else "no"
            assert [group[t]["truth"] for t in ("one", "second", "two", "pair")] == [a, b, aligned, a + " " + b]
            hits["first_copy"] += first == a
            hits["second_copy"] += second == b
            hits["one_prompt_ordered_pair"] += joint == a + " " + b
            hits["one_prompt_equality"] += group["two"]["predicted"] == aligned
            hits["two_prompt_both_correct"] += (first, second) == (a, b)
            hits["two_prompt_equality"] += (first == second) == (a == b)
            pair_channel.append(((a, b), joint))
            split_channel.append(((a, b), (first, second)))
            per_doc[doc].append(((a, b), joint, (first, second)))
            tokens.extend(int(r["input_tokens"]) for r in group.values())
        documents = {doc for doc, _, _ in trials}
        if len(trials) != 4 * len(documents):
            raise ValueError("missing marker assignment")
        results[length] = {"documents": len(documents), "assignments": len(trials),
                           "token_range": [min(tokens), max(tokens)], "correct": dict(hits),
                           "empirical_pair_bits": information_bits(pair_channel),
                           "empirical_two_prompt_bits": information_bits(split_channel),
                           "pair_bits_given_document": mean(information_bits([(z, y) for z, y, _ in cases])
                                                            for cases in per_doc.values()),
                           "two_prompt_bits_given_document": mean(information_bits([(z, y) for z, _, y in cases])
                                                                  for cases in per_doc.values())}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", nargs="+", metavar="CSV")
    parser.add_argument("--boxes", nargs="+", metavar="CSV")
    args = parser.parse_args()
    if not (args.reader or args.boxes):
        parser.error("supply a reader or boxes CSV")
    output = {}
    if args.reader:
        grouped = defaultdict(list)
        for row in read_csv(args.reader):
            grouped[row["task"], row["condition"]].append(row)
        for (task, condition), rows in grouped.items():
            summary = science_scores(rows) if task == "science" else tag_scores(rows)
            output.setdefault(task, {})[condition] = summary
    if args.boxes:
        output["boxes"] = box_scores(read_csv(args.boxes))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
