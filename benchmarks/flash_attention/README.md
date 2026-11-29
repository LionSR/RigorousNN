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

## First comparison with a model

`scripts/compare_attention_cost_model.py` evaluates the communication-versus-computation
model of `RigorousNN/NN/AttentionCost.lean` with the A100 constants (no fitted parameter)
against the forward-pass figures without causal mask.

| | head dim 64 | head dim 128 |
|---|---|---|
| standard attention, predicted communication / computation | 4.9 – 6.5 | 2.4 – 3.3 |
| standard attention, measured overhead (time / matmul time − 1) | 7.4 – 9.8 | 3.7 – 6.4 |
| blocked pass, predicted communication / computation (`Br = 128`) | 1.2 – 1.6 | 1.2 – 1.6 |
| FlashAttention-2, measured overhead | 0.62 – 0.75 | 0.37 – 0.49 |

* For standard attention the model accounts for roughly two thirds of the measured overhead,
  and its prediction that the overhead is inversely proportional to the head dimension
  matches: at the longest sequence the measured overhead is 7.43 for head dimension 64 and
  3.66 for 128.
* For the blocked pass the predicted communication alone is larger than the whole measured
  overhead. The assumption that every block load is paid in full at the slow-memory bandwidth
  is therefore wrong for the published kernels; a cache between the two memory levels, or
  loads overlapping with computation, has to be modelled before absolute throughput can be
  predicted.
* The query-block size is read from the current repository, which may differ from the version
  benchmarked in the paper.

## Limits

* The numbers depend on the library versions and settings of the papers (for example, the
  FlashAttention tables include dropout and a padding mask).
* A bar that is absent or marked OOM is recorded as `null`.
* Peak throughput for FP8 and the bit layout of the FP8 format are not recorded, because the
  passages read do not state them.
