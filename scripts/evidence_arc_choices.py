#!/usr/bin/env python3
"""Score original ARC answer options on matched EntailmentBank evidence prompts."""

import argparse
import csv
import json
import math
from pathlib import Path

import sentencepiece as spm
import torch

from evidence_entailmentbank import annotated_records
from evidence_reader import extra_selections, load_reader, tasks


CONDITIONS = (
    "closed",
    "local8",
    "graph_local8",
    "oracle8",
    "distractors8",
    "pooled8",
    "graph_pooled8",
    "prior_local8",
)
LETTERS = "ABCDE"


def read_arc(files):
    records = {}
    for file in files:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["id"]
            if key in records:
                raise ValueError(f"duplicate ARC question ID {key}")
            if isinstance(row["question"], dict):
                # AI2 original distribution.
                stem = row["question"]["stem"]
                options = row["question"]["choices"]
                labels = [str(option["label"]) for option in options]
                texts = [option["text"] for option in options]
            else:
                # Hugging Face allenai/ai2_arc JSON export.
                stem = row["question"]
                options = row["choices"]
                labels = list(map(str, options["label"]))
                texts = options["text"]
            if not 2 <= len(labels) == len(texts) <= len(LETTERS) or len(
                set(labels)
            ) != len(labels):
                raise ValueError(f"invalid choices for {key}")
            if len(set(texts)) != len(texts):
                raise ValueError(f"duplicate choice text for {key}")
            records[key] = stem, texts, labels.index(str(row["answerKey"]))
    return records


def build_trials(args):
    records = read_arc(args.arc)
    answers = {}
    for source, _, _ in annotated_records(args.eval):
        key = source["id"]
        stem, alternatives, correct = records[key]
        if stem != source["question"] or alternatives[correct] != source["answer"]:
            raise ValueError(
                f"ARC question or correct answer text does not match EntailmentBank for {key}"
            )
        answers[key] = stem, alternatives, correct
    graph_modes = {"graph_local8", "graph_pooled8", "prior_local8"}
    if graph_modes.intersection(args.modes) and not args.graph_manifest:
        raise ValueError("graph or frequency-prior mode requires a selections manifest")
    sources = []
    if set(args.modes) - graph_modes:
        sources.append((tasks(args.eval, args.corpus, args.seed, None), {}))
    if {"graph_local8", "graph_pooled8"}.intersection(args.modes):
        selected = extra_selections(args.graph_manifest)
        sources.append((tasks(args.eval, args.corpus, args.seed, None, selected), {}))
    if "prior_local8" in args.modes:
        manifest = json.loads(Path(args.graph_manifest).read_text(encoding="utf-8"))
        selected = {
            (q, pool): values["base"]
            for q, pools in manifest.items()
            for pool, values in pools.items()
        }
        if any(len(v) != 8 or len(set(v)) != 8 for v in selected.values()):
            raise ValueError("invalid frequency-prior fact selection")
        aliases = {"graph_local8": "prior_local8", "graph_pooled8": None}
        sources.append(
            (tasks(args.eval, args.corpus, args.seed, None, selected), aliases)
        )
    result = {mode: {} for mode in args.modes}
    for source, aliases in sources:
        for key, task, mode, toggle, count, complete, answer, prompt in source:
            mode = aliases.get(mode, mode)
            if task != "science" or mode not in result:
                continue
            stem, alternatives, correct = answers[key]
            marker = "Question: " + stem + "\nGive a short answer."
            if not prompt.endswith(marker) or answer != alternatives[correct]:
                raise ValueError(f"unexpected source prompt for {key}")
            prefix = prompt.removesuffix(marker)
            choices = "\n".join(
                f"{letter}. {text}" for letter, text in zip(LETTERS, alternatives)
            )
            prompt = (
                prefix
                + f"Question: {stem}\nOptions:\n{choices}\nAnswer with the letter of the correct option."
            )
            if key in result[mode]:
                raise ValueError(f"duplicate trial for {key}/{mode}")
            result[mode][key] = prompt, len(alternatives), correct, count, complete
    if any(g.keys() != answers.keys() for g in result.values()):
        raise ValueError("missing ARC trial for at least one question or condition")
    return result


@torch.inference_mode()
def evaluate(args, grid):
    torch.set_num_threads(args.threads)
    tokenizer = spm.SentencePieceProcessor(model_file=args.sentencepiece)
    labels = [tokenizer.encode(letter) for letter in LETTERS]
    if not all(len(choice) == 1 for choice in labels) or len(
        set(choice[0] for choice in labels)
    ) != len(LETTERS):
        raise ValueError("answer letters must be distinct single tokens")
    label_ids = [choice[0] for choice in labels]
    encodings = {
        r[0]: tokenizer.encode(r[0]) + [1]
        for group in grid.values()
        for r in group.values()
    }
    if max(map(len, encodings.values())) > 512:
        raise ValueError("prompt exceeds 512 tokens")
    model = load_reader(args.checkpoint)
    memo = {}
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "question",
                "condition",
                "choices",
                "required",
                "complete",
                "gold",
                "predicted",
                "correct",
                "input_tokens",
                "gold_logit_margin",
            )
        )
        for mode in args.modes:
            trials = grid[mode]
            keys = sorted(trials, key=lambda k: len(encodings[trials[k][0]]))
            for offset in range(0, len(keys), args.batch):
                batch = keys[offset : offset + args.batch]
                prompts = list(
                    dict.fromkeys(
                        trials[key][0] for key in batch if trials[key][0] not in memo
                    )
                )
                if prompts:
                    seqs = [encodings[prompt] for prompt in prompts]
                    ids = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
                    for i, seq in enumerate(seqs):
                        ids[i, : len(seq)] = torch.tensor(seq)
                    logits = model(
                        input_ids=ids,
                        attention_mask=ids.ne(0),
                        decoder_input_ids=torch.zeros((len(seqs), 1), dtype=torch.long),
                        use_cache=False,
                    ).logits[:, 0, label_ids]
                    memo.update(zip(prompts, logits.tolist()))
                for key in batch:
                    prompt, n, gold, count, complete = trials[key]
                    scores = memo[prompt][:n]
                    if not all(map(math.isfinite, scores)):
                        raise ValueError(f"nonfinite scores for {key}")
                    prediction = max(range(n), key=scores.__getitem__)
                    margin = scores[gold] - max(
                        s for j, s in enumerate(scores) if j != gold
                    )
                    writer.writerow(
                        (
                            key,
                            mode,
                            n,
                            count,
                            complete,
                            LETTERS[gold],
                            LETTERS[prediction],
                            int(prediction == gold),
                            len(encodings[prompt]),
                            margin,
                        )
                    )
                stream.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument(
        "--arc",
        nargs="+",
        required=True,
        help="ARC Easy and Challenge validation JSONL files",
    )
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sentencepiece", required=True)
    ap.add_argument("--graph-manifest")
    ap.add_argument(
        "--modes", nargs="+", choices=CONDITIONS, default=list(CONDITIONS[:4])
    )
    ap.add_argument("--seed", type=int, default=197)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if len(set(args.modes)) != len(args.modes) or min(args.threads, args.batch) <= 0:
        ap.error(
            "condition names must be distinct, and threads and batch must be positive"
        )
    grid = build_trials(args)
    evaluate(args, grid)


if __name__ == "__main__":
    main()
