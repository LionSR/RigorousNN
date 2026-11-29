# FlashAttention benchmark targets

`targets.json` collects published speed, memory and accuracy numbers for attention kernels.
They are meant as prediction targets for cost models of attention; nothing in this directory
is a measurement made by this project.

## Sources

| Part of the file | Source |
|---|---|
| `fa1_tables` | appendix tables of FlashAttention, arXiv:2205.14135 (runtime in ms and memory in MB by sequence length; one A100 40 GB) |
| `figures` | bar labels of the speed figures of FlashAttention-2, arXiv:2307.08691 (A100 and H100), and FlashAttention-3, arXiv:2407.08608 (H100, FP16 and FP8), in TFLOPs/s |
| `hand_entered` | the ablation table and the numerical-error table of arXiv:2407.08608, and the FLOPs convention of arXiv:2307.08691 |
| `hardware` | constants quoted in the three papers (number of streaming multiprocessors, on-chip memory, memory bandwidth, peak throughput) |
| `float_formats` | bit layouts of binary32, binary16 and bfloat16 |

## Regenerating

```sh
python3 scripts/extract_flash_attention_benchmarks.py FA1_SRC FA2_SRC FA3_SRC \
  benchmarks/flash_attention/targets.json
```

Each `*_SRC` is the unpacked arXiv e-print of the corresponding paper
(`https://arxiv.org/e-print/<id>`); the sources themselves are not committed. The script needs
`pdftotext`. Figure values are recovered from the positions of the bar labels in the PDF
figures and assigned to a method by their offset from the tick label.

## Checks made on the extracted numbers

* The three rows of the FlashAttention-3 ablation table satisfy
  `TFLOPs/s = 4 · seqlen² · head_dim · heads · batch / time` to the printed precision.
* The largest extracted values agree with the text of the papers: 227 TFLOPs/s for
  FlashAttention-2 on A100 (text: up to 230) and 1171 TFLOPs/s for FP8 on H100 (text: close to
  1.2 PFLOPs/s). For FP16 on H100 the largest bar label is 756 (head dimension 256), while the
  text says up to 740.

## Limits

* The numbers depend on the library versions and settings of the papers (for example, the
  FlashAttention tables include dropout and a padding mask).
* A bar that is absent or marked OOM is recorded as `null`.
* Peak throughput for FP8 and the bit layout of the FP8 format are not recorded, because the
  passages read do not state them.
