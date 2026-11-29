"""Evaluate a frozen T5 with questions supplied after a query-independent encoder prefill.

The joint baseline uses unmodified T5. In conditioned mode the document is fixed while
question tokens may attend to all document tokens in every encoder layer. In separate
mode they attend only within the question. In both modes the decoder sees every final
document and question state. Times and logical accesses are distinct quantities.
"""

import argparse
from collections import defaultdict
import csv

import sentencepiece as spm
import torch
from transformers.modeling_outputs import BaseModelOutput

from evidence_reader import load_reader
from evidence_reader_length import challenges


def prefill(model, ids):
    keys, values, hooks = [], [], []
    for block in model.encoder.block:
        att = block.layer[0].SelfAttention
        for projection, target in ((att.k, keys), (att.v, values)):

            def capture(layer, args, out, target=target, att=att):
                target.append(
                    out.reshape(1, -1, att.n_heads, att.key_value_proj_dim).transpose(
                        1, 2
                    )
                )

            hooks.append(projection.register_forward_hook(capture))
    try:
        doc = model.encoder(input_ids=ids).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    return doc, keys, values


def apply_late_question(model, ids, mask, keys, values):
    encoder = model.encoder
    batch, length = ids.shape
    hidden = encoder.embed_tokens(ids)
    doc_length = keys[0].shape[2]
    pos = torch.arange(doc_length, doc_length + length)
    attention = encoder.block[0].layer[0].SelfAttention
    bias = attention.compute_bias(
        length, doc_length + length, device=ids.device, cache_position=pos
    )
    full_mask = torch.cat(
        [torch.ones(batch, doc_length, dtype=torch.bool), mask], dim=1
    )
    bias = bias.masked_fill(~full_mask[:, None, None, :], torch.finfo(hidden.dtype).min)
    for block, doc_k, doc_v in zip(encoder.block, keys, values, strict=True):
        layer = block.layer[0]
        att = layer.SelfAttention
        normed = layer.layer_norm(hidden)

        def project(proj):
            return (
                proj(normed)
                .reshape(batch, length, att.n_heads, att.key_value_proj_dim)
                .transpose(1, 2)
            )

        q = project(att.q)
        k = torch.cat([doc_k.expand(batch, -1, -1, -1), project(att.k)], dim=2)
        v = torch.cat([doc_v.expand(batch, -1, -1, -1), project(att.v)], dim=2)
        weights = (q @ k.transpose(-2, -1) + bias).softmax(dim=-1)
        read = (weights @ v).transpose(1, 2).reshape(batch, length, -1)
        hidden = block.layer[-1](hidden + att.o(read))
    return encoder.final_layer_norm(hidden)


def reference(model, tids, mask, doc_length):
    """Independently recompute the full encoder with document-to-question attention blocked."""

    def block_edges(layer, args, kwargs):
        full = kwargs["mask"].expand(-1, -1, tids.shape[1], -1).clone()
        full[:, :, :doc_length, doc_length:] = torch.finfo(full.dtype).min
        return args, {**kwargs, "mask": full}

    hook = (
        model.encoder.block[0]
        .layer[0]
        .SelfAttention.register_forward_pre_hook(block_edges, with_kwargs=True)
    )
    try:
        return model.encoder(input_ids=tids, attention_mask=mask).last_hidden_state
    finally:
        hook.remove()


def run(args):
    torch.set_num_threads(args.threads)
    sp = spm.SentencePieceProcessor(model_file=args.sentencepiece)
    model = load_reader(args.checkpoint)
    labels = {
        c: sp.encode(c)[0]
        for c in ("yes", "no", "red", "blue")
        if len(sp.encode(c)) == 1
    }
    groups = defaultdict(list)
    for row in challenges(
        args.lengths, args.contexts, args.seed, ("one", "second", "two")
    ):
        doc, question = row[-1].rsplit("\n", 1)
        groups[(row[0], row[1], row[4], row[5], doc)].append((row, question))
    with open(args.output, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "records",
                "document",
                "first_row",
                "second_row",
                "first_tag",
                "second_tag",
                "task",
                "truth",
                "mode",
                "prediction",
                "doc_tokens",
                "question_tokens",
                "encoder_cache_bytes",
                "reference_error",
            )
        )
        for gi, ((length, document, _, _, text), rows) in enumerate(groups.items()):
            doc_ids = sp.encode(text)
            seqs = [sp.encode(question) + [1] for _, question in rows]
            for (row, question), encoded in zip(rows, seqs, strict=True):
                assert doc_ids + encoded == sp.encode(row[-1]) + [1]
            dids = torch.tensor([doc_ids])
            qids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(v) for v in seqs], batch_first=True, padding_value=0
            )
            qmask = qids.ne(0)
            batch = len(qids)
            tids = torch.cat([dids.expand(batch, -1), qids], dim=1)
            mask = tids.ne(0)
            doc, keys, values = prefill(model, dids)
            cache_bytes = doc.numel() * doc.element_size()
            kv_bytes = sum(a.numel() * a.element_size() for a in keys + values)
            for mode in args.modes:
                ref_err = ""
                if mode == "joint":
                    both = model.encoder(
                        input_ids=tids, attention_mask=mask
                    ).last_hidden_state
                else:
                    if mode == "separate":
                        question = model.encoder(
                            input_ids=qids, attention_mask=qmask
                        ).last_hidden_state
                    else:
                        question = apply_late_question(model, qids, qmask, keys, values)
                    both = torch.cat([doc.expand(batch, -1, -1), question], dim=1)
                    if mode == "conditioned" and gi == 0:
                        ref = reference(model, tids, mask, len(doc_ids))
                        ref_err = (both[mask] - ref[mask]).abs().max().item()
                        torch.testing.assert_close(
                            both[mask], ref[mask], atol=5e-4, rtol=5e-4
                        )
                logits = model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=both),
                    attention_mask=mask,
                    decoder_input_ids=torch.zeros((batch, 1), dtype=torch.long),
                    use_cache=False,
                ).logits[:, 0]
                for i, ((row, _), seq) in enumerate(zip(rows, seqs, strict=True)):
                    choices = ("yes", "no") if row[-3] == "two" else ("red", "blue")
                    p = max(choices, key=lambda c: float(logits[i, labels[c]]))
                    retained = (
                        cache_bytes + kv_bytes
                        if mode == "conditioned"
                        else (cache_bytes if mode == "separate" else "")
                    )
                    writer.writerow(
                        (*row[:-1], mode, p, len(doc_ids), len(seq), retained, ref_err)
                    )
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sentencepiece", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contexts", type=int, default=8)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2, 16, 64])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["joint", "conditioned", "separate"],
        default=["joint", "conditioned", "separate"],
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=307)
    with torch.inference_mode():
        args = parser.parse_args()
        if min(args.contexts, args.threads) <= 0 or not all(2 <= n <= 1000 for n in args.lengths):
            parser.error("counts must be positive and document lengths must be between 2 and 1000")
        run(args)
