#!/usr/bin/env python3
"""Paired science-answer and hidden-tag evaluation on EntailmentBank Task 2.

The prefill retrieval stage ranks only the public fact text. An evaluator
chooses two distinct proof leaves as terminal operands. It toggles one tag per
pair. When at least one operand is missing, the toggle is applied to a missing
one so the actual reader sees identical prompts with opposite correct answers.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import sentencepiece as spm
import torch
from transformers import T5Config, T5ForConditionalGeneration

from evidence_entailmentbank import BM25, annotated_records, normalize


def load_reader(filename):
    """Invert TorchText's published HF-to-T5 name mapping without changing tensors."""
    state = torch.load(filename, map_location="cpu", weights_only=True)
    config = T5Config(vocab_size=32128, d_model=768, d_kv=64, d_ff=2048,
                      num_layers=12, num_decoder_layers=12, num_heads=12,
                      feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                      decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    shared = state["token_embeddings.weight"]
    converted = {"shared.weight": shared, "encoder.embed_tokens.weight": shared,
                 "decoder.embed_tokens.weight": shared, "lm_head.weight": state["lm_head.weight"]}
    used = {"token_embeddings.weight", "lm_head.weight"}
    for side in ("encoder", "decoder"):
        def take(dst, src):
            converted[side + "." + dst] = state[side + "." + src]
            used.add(side + "." + src)

        take("final_layer_norm.weight", "norm.weight")
        for i in range(config.num_layers):
            block = f"block.{i}.layer."
            layer = f"layers.{i}."
            ff = "1" if side == "encoder" else "2"
            for dst, src in (("wi_0", "linear1_0"), ("wi_1", "linear1_1"), ("wo", "linear2")):
                take(block + ff + ".DenseReluDense." + dst + ".weight", layer + src + ".weight")
            take(block + "0.layer_norm.weight", layer + "norm1.weight")
            take(block + ff + ".layer_norm.weight", layer + "norm2.weight")
            attentions = [("0.SelfAttention.", "self_attn.")]
            if side == "decoder":
                take(block + "1.layer_norm.weight", layer + "norm3.weight")
                attentions.append(("1.EncDecAttention.", "cross_attn."))
            for dst, src in attentions:
                for target, source in (("q", "q_proj_weight"), ("k", "k_proj_weight"),
                                       ("v", "v_proj_weight"), ("o", "out_proj.weight")):
                    take(block + dst + target + ".weight", layer + src + source)
            if i == 0:
                take(block + "0.SelfAttention.relative_attention_bias.weight",
                     layer + "self_attn.relative_attention_bias.weight")
    for key in set(state) - used:
        if key != "encoder.token_embeddings.weight" or not torch.equal(shared, state[key]):
            raise ValueError(f"unconsumed TorchText parameter {key}")
    with torch.device("meta"):
        model = T5ForConditionalGeneration(config)
    model.load_state_dict(converted, strict=True, assign=True)
    return model.eval()


def hashed(seed, *parts):
    return hashlib.sha256(json.dumps((seed, *parts), ensure_ascii=False).encode()).digest()


def answer_tokens(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in {"a", "an", "the"}]


def answer_metrics(prediction, truth):
    a, b = answer_tokens(prediction), answer_tokens(truth)
    overlap = sum((Counter(a) & Counter(b)).values())
    f1 = 2 * overlap / (len(a) + len(b)) if a or b else 1.0
    return float(a == b), f1


def extra_selections(path):
    """Only the public addresses chosen by the train/dev-frozen graph router enter the prompt."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = {}
    for key, pools in manifest.items():
        for pool in ("official", "pooled"):
            facts = pools[pool]["cooccurrence"]
            if len(facts) != 8 or len(set(facts)) != 8:
                raise ValueError(f"invalid eight-fact selection for {key} in {pool}")
            selected[key, pool] = facts
    return selected


def tasks(path, corpus_path, seed, limit, extra=None):
    rows = list(annotated_records(path))
    corpus = {normalize(t) for t in json.loads(Path(corpus_path).read_text()).values()}
    for _, candidates, _ in rows:
        corpus.update(candidates)
    ranker = BM25(corpus)
    for ri, (row, candidates, gold) in enumerate(rows):
        key = row["id"]
        if limit is not None and ri >= limit:
            break
        question = row["question"]
        pool = {ranker.ids[t] for t in candidates}
        local = [ranker.texts[i] for i in ranker.rank(question, pool)]
        shared = [ranker.texts[i] for i in ranker.rank(question)[:8]]
        shuffled = lambda texts: sorted(texts, key=lambda x: hashed(seed, key, "order", x))
        distractors = shuffled(candidates - gold)
        if len(distractors) < 8:
            raise ValueError(f"too few distractors for {key}")
        targets = sorted(gold, key=lambda x: hashed(seed, key, "terminal", x))
        natural = {"closed": [], "distractors8": distractors[:8], "local8": local[:8],
                   "pooled8": shared, "oracle8": (targets + distractors)[:8]}
        if extra is not None:
            natural = {"graph_local8": extra[key, "official"], "graph_pooled8": extra[key, "pooled"]}
            if not set(natural["graph_local8"]) <= candidates:
                raise ValueError(f"nonlocal official candidate for {key}")
            if not set(natural["graph_pooled8"]) <= corpus:
                raise ValueError(f"unknown pooled candidate for {key}")
        for mode, selected in natural.items():
            context = "\n".join("- " + fact for fact in shuffled(selected))
            prefix = ("Facts:\n" + context + "\n\n") if selected else ""
            prompt = prefix + "Question: " + question + "\nGive a short answer."
            yield (key, "science", mode, 0, len(gold), int(gold.issubset(selected)),
                   row["answer"], prompt)
        if len(targets) < 2:
            continue
        pair = targets[:2]
        selected_modes = (natural if extra is not None else
                          {"local8": local[:8], "pooled8": shared, "oracle8": natural["oracle8"], "operands": pair})
        for mode, selected in selected_modes.items():
            missing = [fact for fact in pair if fact not in selected]
            pivot = missing[0] if missing else pair[0]
            for toggled in (0, 1):
                def flag(fact):
                    bit = (hashed(seed, key, "tag", fact)[0] & 1) ^ (toggled and fact == pivot)
                    return "red" if bit else "blue"
                if mode == "operands":
                    prompt = (f"The first marker is {flag(pair[0])}. The second marker is {flag(pair[1])}. "
                              "Are the two markers the same? Answer yes or no.")
                else:
                    context = "\n".join(f"{flag(fact)} | {fact}" for fact in shuffled(selected))
                    prompt = (f"Tagged facts:\n{context}\n\nFirst fact: {pair[0]}\nSecond fact: {pair[1]}\n"
                              "Do these two facts have the same tag? Answer yes or no.")
                truth = "yes" if flag(pair[0]) == flag(pair[1]) else "no"
                yield (key, "tags", mode, toggled, len(pair), int(not missing), truth, prompt)


@torch.inference_mode()
def run(model, sp, trials, output, batch_size, max_answer):
    yes = sp.encode("yes")
    no = sp.encode("no")
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("expected single-token yes and no choices")
    encodings = {}
    for row in trials:
        encodings.setdefault((row[1], row[-1]), sp.encode(row[-1]) + [1])
    if max(map(len, encodings.values())) > 512:
        raise ValueError("prompt exceeds the 512-token experimental limit")
    predictions = {}
    for task in ("tags", "science"):
        keys = sorted((key for key in encodings if key[0] == task), key=lambda k: len(encodings[k]))
        for offset in range(0, len(keys), batch_size):
            batch = keys[offset:offset + batch_size]
            length = max(len(encodings[k]) for k in batch)
            ids = torch.zeros((len(batch), length), dtype=torch.long)
            for i, key in enumerate(batch):
                seq = encodings[key]
                ids[i, :len(seq)] = torch.tensor(seq)
            mask = ids.ne(0)
            if task == "tags":
                start = torch.zeros((len(batch), 1), dtype=torch.long)
                scores = model(input_ids=ids, attention_mask=mask, decoder_input_ids=start).logits[:, 0]
                labels = torch.argmax(scores[:, [no[0], yes[0]]], dim=1)
                answers = ["yes" if label else "no" for label in labels.tolist()]
            else:
                generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                           num_beams=1, max_new_tokens=max_answer)
                answers = [sp.decode([v for v in line if v not in (0, 1)]) for line in generated.tolist()]
            predictions.update(zip(batch, answers))
    writer = csv.writer(output)
    writer.writerow(("question", "task", "condition", "toggled", "required", "complete", "gold",
                     "prediction", "exact", "token_f1", "input_tokens"))
    for key, task, condition, toggled, count, complete, truth, prompt in trials:
        prediction = predictions[task, prompt]
        em, f1 = answer_metrics(prediction, truth)
        writer.writerow((key, task, condition, toggled, count, complete, truth, prediction,
                         em, f1, len(encodings[task, prompt])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sentencepiece", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--graph-manifest", help="evaluate only the train/dev-frozen cooccurrence selections JSON produced by evidence_complement.py")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--max-answer", type=int, default=16)
    ap.add_argument("--seed", type=int, default=197)
    args = ap.parse_args()
    if min(args.threads, args.batch, args.max_answer) < 1 or (args.limit is not None and args.limit < 1):
        ap.error("thread, batch, answer and optional example limits must be positive")
    torch.set_num_threads(args.threads)
    model = load_reader(args.checkpoint)
    sp = spm.SentencePieceProcessor(model_file=args.sentencepiece)
    extra = extra_selections(args.graph_manifest) if args.graph_manifest else None
    samples = list(tasks(args.eval, args.corpus, args.seed, args.limit, extra))
    destination = Path(args.output)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination.parent,
                                prefix=destination.name + ".", delete=False) as f:
            temporary = Path(f.name)
            run(model, sp, samples, f, args.batch, args.max_answer)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
