# Estimating missing softmax mass with sampled Qwen keys

The frozen Qwen3-0.6B layer-zero reader starts with the exact same oracle-selected raw value addresses as the equal-count, uniform-residual control. The 4,096-token prefix, eight causal continuation positions, 16 query heads and eight KV groups come from the captured Q/K/V tensors. Eight calibration stories determine the selector's original rank-two basis. Evaluation uses eight separate stories, four from each Sherlock Holmes collection. This test varies only the estimate of attention mass omitted from the selected addresses.

For a query head let $S$ be the fixed selected prefix set of size $c$, $L$ the visible continuation including the current token, and $U$ a uniformly sampled size-$m$ subset of the other $N=4096-c$ prefix keys. The two query heads in a KV group share $S$ and $U$. The script computes each observed unnormalized logit $z_i=q^\top k_i/\sqrt{128}$ from native Q/K. Write $a_i=\exp z_i$. The estimated omitted partition is $\hat O=N\sum_{i\in U}a_i/m$. Assign each selected value coefficient

$$\tilde w_i=\frac{a_i+\hat O/c}{\sum_{j\in S} a_j+\sum_{j\in L} a_j+\hat O}.$$

The omitted partition estimate is unbiased for fixed logits. The ratio forming the estimated prefix mass has finite-sample bias. Multiplying every observed $a_i$ by the same positive constant multiplies both numerator and denominator by that constant. A stable implementation therefore subtracts the maximum *observed* logit before exponentiating. Its inputs consist only of selected, visible-suffix and sampled scores. The full dense prefix row supplies the controlled addresses and evaluation target. Offline checks reproduce the sparse-softmax and exact-mass projected/head errors for each story and recover exact-mass coefficients when every omitted key is supplied.

## Frozen results

| Readout | Head relative RMSE | Projected relative RMSE | Prefix-mass bias | Prefix-mass MAE | Prefix-mass RMSE |
|---|---:|---:|---:|---:|---:|
| Sparse softmax | 52.94% | 41.19% | −0.1568 | 0.1568 | 0.2224 |
| 8 sampled keys | 60.13% | 35.24% | −0.0475 | 0.0710 | 0.1144 |
| 32 sampled keys | 60.54% | 33.81% | −0.0173 | 0.0451 | 0.0779 |
| 128 sampled keys | 59.96% | 32.71% | −0.0070 | 0.0257 | 0.0454 |
| Exact omitted mass | 59.76% | 32.18% | 0 | 0 | 0 |

The mean actual prefix mass was 0.4792. Relative RMSE pools squared error for individual draws across eight fixed seeds and divides by the pooled squared target norm. Projected RMSE at 128 samples spanned 32.53–32.91% across the eight individual seeds. Every sampling budget improves the projected metric over sparse softmax on seven of the eight stories. *The Reigate Puzzle* goes the other way, with 40.47% for sparse softmax, 41.99% for 128 samples and 41.88% for exact mass. For every other story the projected ranking from lowest to highest error was exact mass, 128, 32, 8, sparse softmax. The JSON reports the rankings for projected and unprojected outputs separately.

The fixed support averages 5.652 selected value vectors per KV group and query position. All compared readouts use these same vectors. Post-selection, each sampled estimator additionally consumes 8, 32 or 128 distinct 128-coordinate key vectors and computes 16, 64 or 256 extra dot products across the two grouped heads. For binary32 captures the logical key payloads are 4,096, 16,384 or 65,536 bytes per KV group and query. Key bytes at the selected addresses and 4.5 visible local keys on average are common to all treatments. The same random key priority is reused across continuation positions, permitting reuse across queries. Physical memory traffic, address selection cost and end-to-end latency require separate measurement.

## Reproduction

Place `sampled_mass.py` alongside `qwen_hybrid.py` in the Qwen frozen-head package. Use its pinned checkpoint, manifest and native Q/K/V dumps. This command cross-checks the existing `mass_controls.py` results and emits only first-seed, first-story-per-book files for the two prespecified native interventions. The tensor format is little-endian float32 with shape `[8,16,128]`, measured before the output projection.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python sampled_mass.py --panel panel --native tensors --model "$QWEN_GGUF" \
  --reference-mass mass.json --output mass-sampled.json --delta-dir intervened
```

`pooled`, `per_story`, `story_rankings` and `raw` in the output retain the aggregate, story-level and seed-level measurements. Seeds 107, 211, 307, 401, 503, 601, 701 and 809, the three nested sample sizes, and the common within-group sampling scheme were fixed before computing the first result. The intervention uses seed 107 and filenames ending in `.sample_32.delta.f32` and `.sample_128.delta.f32`.
