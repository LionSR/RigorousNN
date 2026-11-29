"""Independently compare dequantized Hugging Face Qwen3 layer-zero projections to native capture."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)


class Traits(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("block", ct.c_int64),
        ("interleave", ct.c_int64),
        ("size", ct.c_size_t),
        ("quantized", ct.c_bool),
        ("to_float", ct.c_void_p),
        ("from_float", ct.c_void_p),
    ]


def errors(pred, ref):
    d = pred.astype(np.float64) - ref.astype(np.float64)
    return dict(
        relative_rmse=float(np.linalg.norm(d) / np.linalg.norm(ref)),
        max_abs=float(np.abs(d).max()),
        cosine=float(np.vdot(pred, ref) / (np.linalg.norm(pred) * np.linalg.norm(ref))),
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    for k in ("model", "runtime", "capture_prefix", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    gg = GGUFReader(a.model)
    tensors = {t.name: t for t in gg.tensors}
    tokens = np.fromfile(str(a.capture_prefix) + ".tokens.i32", dtype="<i4")
    if not 1 <= len(tokens) <= 256:
        raise ValueError("short native trace required")
    lib = ct.CDLL(str(a.runtime.resolve() / "libggml-base.so"))

    class Init(ct.Structure):
        _fields_ = [("mem_size", ct.c_size_t), ("mem_buffer", ct.c_void_p), ("no_alloc", ct.c_bool)]

    lib.ggml_init.argtypes = [Init]
    lib.ggml_init.restype = ct.c_void_p
    native_context = lib.ggml_init(Init(65536, None, True))
    if not native_context:
        raise RuntimeError("failed to initialize native fp16 dequantization tables")
    lib.ggml_get_type_traits.argtypes = [ct.c_int]
    lib.ggml_get_type_traits.restype = ct.POINTER(Traits)

    def unpack(name, ids=None):
        t = tensors[name]
        data = t.data if ids is None else t.data[ids]
        z = dequantize(data, t.tensor_type).astype(np.float32)
        if t.tensor_type.name != "F32":
            source = np.ascontiguousarray(data[0])
            native = np.empty_like(z[0])
            ptr = lib.ggml_get_type_traits(int(t.tensor_type)).contents.to_float
            if not ptr:
                raise ValueError("missing native dequantizer")
            ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)(ptr)(
                source.ctypes.data, native.ctypes.data, native.size
            )
            np.testing.assert_array_equal(z[0], native)
        return torch.from_numpy(z.copy())

    config = Qwen3Config(
        hidden_size=1024,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1.0e6,
        rms_norm_eps=1.0e-6,
        attention_bias=False,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    att = Qwen3Attention(config, layer_idx=0).eval()
    norm = Qwen3RMSNorm(1024, eps=1.0e-6)
    norm.weight.copy_(unpack("blk.0.attn_norm.weight"))
    for attr, name in [
        ("q_proj", "q"),
        ("k_proj", "k"),
        ("v_proj", "v"),
        ("o_proj", "output"),
        ("q_norm", "q_norm"),
        ("k_norm", "k_norm"),
    ]:
        getattr(att, attr).weight.copy_(unpack("blk.0.attn_" + name + ".weight"))
    h = norm(unpack("token_embd.weight", tokens)[None])
    pos = torch.arange(len(tokens))[None]
    cos, sin = Qwen3RotaryEmbedding(config)(h, pos)
    q = att.q_norm(att.q_proj(h).reshape(1, -1, 16, 128)).transpose(1, 2)
    k = att.k_norm(att.k_proj(h).reshape(1, -1, 8, 128)).transpose(1, 2)
    v = att.v_proj(h).reshape(1, -1, 8, 128).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    mask = torch.full((len(tokens), len(tokens)), float("-inf")).triu(1)[None, None]
    projected, w = att(h, position_embeddings=(cos, sin), attention_mask=mask)
    headout = (w @ v.repeat_interleave(2, 1)).transpose(1, 2).contiguous()
    torch.testing.assert_close(att.o_proj(headout.reshape(1, len(tokens), -1)), projected)
    metrics = {}
    for name, x in [
        ("Qcur-0", q.transpose(1, 2)),
        ("Kcur-0", k.transpose(1, 2)),
        ("Vcur-0", v.transpose(1, 2)),
        ("kqv_out-0", headout),
    ]:
        pred = x[0].numpy()
        ref = np.fromfile(str(a.capture_prefix) + "." + name, dtype="<f4").reshape(pred.shape)
        metrics[name] = errors(pred, ref)
    a.out.write_text(json.dumps(dict(tokens=len(tokens), metrics=metrics), indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
