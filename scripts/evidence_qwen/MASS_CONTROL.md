# Preserving attention mass changes the raw-read comparison

With exactly the same raw addresses, redistributing omitted prefix mass among their values lowers projected relative RMSE from 0.756 to 0.322. Two fixed half-prefix sums plus raw reads score 0.473. The original comparison used the exact dense coefficients for selected raw addresses and assigned zero coefficient to every unselected address. These subsequent controls test how much that readout decision affects the result.

All conditions use the same native captures, calibration split and eight held-out stories. For each KV-group/query instance, every raw-only rule below receives the same four, five or six raw vectors. The addresses maximize the summed squared weights of the two query heads, and both heads can read all of them. Each head uses its own exact coefficient row. Let $m$ be the total dense attention mass on the 4,096-token prefix, $s$ its mass on the selected addresses, $c$ the number of selected addresses, and $w_i$ the dense coefficient of selected position $i$.

| Readout | Coefficient assigned to selected address | Mean relative row error | Head relative RMSE | Projected relative RMSE |
|---|---|---:|---:|---:|
| Original raw-only projection | $w_i$ | 0.646 | 0.715 | 0.756 |
| Sparse softmax | $w_i/(1-m+s)$ | 1.634 | 0.529 | 0.412 |
| Rescale to preserve prefix mass | $w_i m/s$ | 3.399 | 0.650 | 0.347 |
| Assign omitted mass uniformly | $w_i+(m-s)/c$ | 2.892 | 0.598 | 0.322 |
| Two half-prefix sums plus pooled greedy raw reads | Fitted coefficients on sums and raw addresses | 0.693 | 0.554 | 0.473 |

Sparse softmax restricts the normalization to the selected prefix tokens and all visible continuation tokens. The other two new rules preserve the original total prefix mass. Each exactly recovers the prefix contribution when every value vector in the prefix is identical. The uniform correction also minimizes squared coefficient error among coefficient vectors on those addresses with the specified total mass. These rules require the score information already available to the oracle router in the experiment. A deployed system that skips scoring unselected keys would need a way to estimate any unseen mass it uses.

All three follow-up raw readouts have lower projected error than the fixed half-sum policy on every held-out story. The uniform-residual rule reduces projected RMSE by 31.92% against fixed halves. Its book-stratified paired bootstrap interval is 26.06% to 36.74%, conditional on this small fixed evaluation. The lower preprojection head RMSE of fixed halves compared with uniform redistribution, and the improvement of sparse softmax on the pooled head RMSE, show that both the readout and the chosen error metric affect the ranking. The new policies were chosen after reviewing the initial results on these same stories.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python mass_controls.py --panel panel --native tensors --model "$QWEN_GGUF" \
  --output mass.json --delta-dir intervened
```

The optional delta export contains approximate minus exact prefix contributions before the output projection for the first held-out story from each book. Filenames use the suffixes `raw_sparse_softmax`, `raw_mass_rescale` and `raw_uniform_residual`. Each little-endian binary32 array has shape `[8,16,128]`.
