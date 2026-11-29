#!/usr/bin/env python3
"""Compare single-copy, paired-copy and parity decisions on identical frozen FLAN contexts.

Every document is tested with all four values of the two requested markers.
All rows are visible in every condition. The split-read control combines the
two separately queried colors and therefore uses two complete encoder passes.
"""
import argparse
import csv
import random

import sentencepiece as spm
import torch
from transformers.modeling_outputs import BaseModelOutput

from evidence_reader import load_reader


def challenges(lengths, documents, seed, tasks, reverse=False):
    for length in lengths:
        for document in range(documents):
            rng = random.Random((seed * 1024 + document) * 4096 + length)
            ids = rng.sample(range(10, 1010), length)
            colors = [rng.choice(("red", "blue")) for _ in ids]
            left, right = sorted(rng.sample(range(length), 2))
            first_row, second_row = (right, left) if reverse else (left, right)
            first_id, second_id = ids[first_row], ids[second_row]
            for left_tag in ("red", "blue"):
                for right_tag in ("red", "blue"):
                    colors[left], colors[right] = left_tag, right_tag
                    first, second = colors[first_row], colors[second_row]
                    text = "\n".join(f"Box {i} is {c}." for i, c in zip(ids, colors))
                    variants = {
                        "one": (first, f"What color is box {first_id}? Answer red or blue."),
                        "second": (second, f"What color is box {second_id}? Answer red or blue."),
                        "pair": (first + " " + second,
                                 f"What colors are box {first_id} and box {second_id}, respectively? "
                                 "Answer with the two colors in order."),
                        "two": ("yes" if first == second else "no",
                                f"Are box {first_id} and box {second_id} the same color? Answer yes or no."),
                    }
                    for task in tasks:
                        truth, question = variants[task]
                        yield (length, document, first_row, second_row, first, second, task, truth,
                               text + "\n" + question)


def choice_scores(model, ids, mask, task, labels):
    batch = len(ids)
    start = torch.zeros((batch, 1), dtype=torch.long)
    if task != "pair":
        choices = ("yes", "no") if task == "two" else ("red", "blue")
        scores = model(input_ids=ids, attention_mask=mask, decoder_input_ids=start,
                       use_cache=False).logits[:, 0]
        return choices, scores[:, [labels[c] for c in choices]]
    # Two decoder paths cover all four candidate two-token strings. Encoder work
    # is shared inside each prompt, as it would be in ordinary generation.
    colors = ("red", "blue")
    color_ids = [labels[c] for c in colors]
    encoded = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    prefix = torch.tensor([[0, color_ids[0]], [0, color_ids[1]]]).repeat(batch, 1)
    attention = mask.repeat_interleave(2, dim=0)
    expanded = BaseModelOutput(last_hidden_state=encoded.repeat_interleave(2, dim=0))
    logits = model(encoder_outputs=expanded, attention_mask=attention, decoder_input_ids=prefix,
                   use_cache=False).logits.log_softmax(-1).reshape(batch, 2, 2, -1)
    first = logits[:, 0, 0, color_ids]
    second = logits[:, :, 1, color_ids]
    score = (first.unsqueeze(-1) + second).reshape(batch, 4)
    return tuple(a + " " + b for a in colors for b in colors), score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sentencepiece", required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2, 16, 64, 256])
    parser.add_argument("--contexts", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", choices=("one", "second", "pair", "two"),
                        default=["one", "second", "pair", "two"])
    parser.add_argument("--reverse", action="store_true", help="ask about the later record first")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=307)
    args = parser.parse_args()
    if not all(2 <= n <= 1000 for n in args.lengths) or min(args.contexts, args.batch, args.threads) <= 0:
        parser.error("requested records must fit the 1000 distinct box IDs and sample counts must be positive")
    torch.set_num_threads(args.threads)
    sp = spm.SentencePieceProcessor(model_file=args.sentencepiece)
    labels = {}
    for word in ("red", "blue", "yes", "no"):
        tokens = sp.encode(word)
        if len(tokens) != 1:
            raise ValueError(f"expected a single decoder token for {word}")
        labels[word] = tokens[0]
    for a in ("red", "blue"):
        for b in ("red", "blue"):
            if sp.encode(a + " " + b) != [labels[a], labels[b]]:
                raise ValueError("unexpected two-color tokenization")
    model = load_reader(args.checkpoint)
    records = list(challenges(args.lengths, args.contexts, args.seed, args.tasks, args.reverse))
    records.sort(key=lambda z: (z[0], z[6]))
    with open(args.output, "w", newline="", encoding="utf-8") as f, torch.inference_mode():
        writer = csv.writer(f)
        writer.writerow(("records", "document", "first_row", "second_row", "first_tag", "second_tag",
                         "task", "truth", "predicted", "input_tokens", "logit_margin"))
        for length in args.lengths:
            for task in args.tasks:
                group = [row for row in records if row[0] == length and row[6] == task]
                for offset in range(0, len(group), args.batch):
                    block = group[offset:offset + args.batch]
                    seqs = [sp.encode(row[-1]) + [1] for row in block]
                    ids = torch.zeros((len(block), max(map(len, seqs))), dtype=torch.long)
                    for i, seq in enumerate(seqs):
                        ids[i, :len(seq)] = torch.tensor(seq)
                    choices, scores = choice_scores(model, ids, ids.ne(0), task, labels)
                    for row, score, seq in zip(block, scores, seqs):
                        target = choices.index(row[-2])
                        margin = score[target] - max(score[i] for i in range(len(choices)) if i != target)
                        writer.writerow((*row[:-1], choices[int(score.argmax())], len(seq), float(margin)))
                    f.flush()


if __name__ == "__main__":
    main()
