# Qwen3 attention-value reads on a 4,096-token prefix

At a matched number of distinct value-vector fetches, projected relative RMSE was 0.756 for zero-filled raw reads, 0.473 for two fixed half-prefix sums plus raw reads, and 0.322 for raw reads distributing the omitted prefix attention mass across the same selected values. The mass-preserving rule uses the true total attention mass on the prefix. The measured output is the contribution of prefix values to layer zero at eight continuation positions. This comparison motivates testing how cheaply that mass can be estimated. [Raw-value coefficient comparison](MASS_CONTROL.md)

## Model and documents

The checkpoint is Docker Model Runner’s Q4_K_M conversion of Qwen3-0.6B, with GGUF SHA-256 `ebfd42b196c529c3b692c549585e62cc6e817b5a5aff8375b3724cdfbafa651a`. The b5327 CPU build of llama.cpp supplies the tokenizer and the native rotated queries, rotated keys and projected values. The first block has 16 query heads, eight key/value groups and 128 components per head. Each pair of query heads shares one native set of value rows. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Docker Qwen3 distribution](https://hub.docker.com/r/ai/qwen3) · [llama.cpp b5327](https://github.com/ggml-org/llama.cpp/releases/tag/b5327)

Eight stories from each of two Sherlock Holmes collections provide a matched corpus. Within each book, the script orders story filenames by a fixed SHA-256 rule and takes the first eight with at least 4,104 native tokens. It alternates calibration and evaluation assignments in that order. Each story occurs in exactly one split. The two books each supply four calibration and four evaluation documents. The input is continuous paragraph text from each story, starting at the first paragraph. There is no chat template or BOS insertion. The emitted manifest records the story identifiers, pinned source revisions, exact text and token hashes, and split. The Standard Ebooks editions publish their contributions under CC0. [Adventures source](https://github.com/standardebooks/arthur-conan-doyle_the-adventures-of-sherlock-holmes/tree/6c94b03802c2fb2059b7f1521665a601d640f77e) · [Memoirs source](https://github.com/standardebooks/arthur-conan-doyle_the-memoirs-of-sherlock-holmes/tree/c66ec0e4e37f65e71bab4600d496b77388bdbc51)

## Measured output

For each query position 4,096 through 4,103 and head, reconstruct the causal softmax using the native binary32 Q and K, dot-product scaling by $1/\sqrt{128}$, and float64 accumulation. Keep the first 4,096 weights in a vector $w$. Their sum averages 0.479 across the 1,024 evaluation head rows. The denominator includes every visible prefix and continuation position through the current query. The prefix contribution is $y=w^T V$, where $V$ contains the first 4,096 native value vectors for that head’s KV group. Concatenating the 16 head contributions and applying the same dequantized output projection to both estimate and target gives the projected error. For each output space, relative RMSE is $\sqrt{\sum\|\hat y-y\|_2^2/\sum\|y\|_2^2}$ across held-out documents and query positions.

For PCA measurements, the calibration matrix for each KV group contains 128 coefficient rows from eight calibration stories, eight query positions and the two heads sharing that group. Two leading uncentered right singular vectors of that matrix give the signed measurements. Each document stores the corresponding two binary32 weighted sums of its prefix values per KV group. The fixed alternative uses a scaled sum over each consecutive 2,048-token half of the prefix. Scaling each sum by $1/\sqrt{2048}$ makes the two rows orthonormal. Either pair of summaries adds 8 KiB per document in this layer at binary32 precision. The evaluator keeps raw values available for subsequent point reads. The position-dependent PCA basis contains $8\times2\times4096$ shared binary32 coefficients, while the two half-prefix sums use a fixed position rule.

The router sees the exact attention coefficients. The measurement and selected raw values have separate fitted coefficients for each query head. Greedy address selection projects out the measurement span and previously chosen coordinate directions, then maximizes squared residual correlation after adjusting for the remaining coordinate norm. The reported traffic counts are logical value vectors. The experiment does not measure key access, score generation, physical device traffic or end-to-end latency.

## Four vectors per query head

| Policy | Unique vectors per group/query | Mean relative row error | Head-output relative RMSE | Projected relative RMSE |
|---|---:|---:|---:|---:|
| Four raw values, largest attention weights | 6.848 | 0.544 | 0.737 | 0.778 |
| Two PCA measurements and two raw values | 5.652 | 0.580 | 0.657 | 0.623 |
| Two fixed half-prefix sums and two raw values | 5.576 | 0.639 | 0.580 | 0.492 |

A query head’s two raw choices in the mixed policies use orthogonal matching pursuit. Values at coincident raw addresses can be fetched once for both query heads. The normalized coefficient error $\|w-\hat w\|_2/\|w\|_2$ measures worst-case scalar-value behavior under an $\ell_2$ norm constraint. In the per-head PCA comparison this error gets larger on each test story, while the model’s actual value-output error gets smaller on each.

## Equal distinct value-vector counts within each GQA group

Let $c$ be the two PCA summaries plus the size of the union of the two per-head raw address sets from the previous comparison. Each group/query now gives every participating policy exactly $c$ vectors, shared by both query heads. Of the 512 group/query cases, 20 use four vectors, 138 use five and 354 use six.

| Shared policy | Mean relative row error | Head-output relative RMSE | Projected relative RMSE |
|---|---:|---:|---:|
| Raw addresses ranked by sum of squared weights | 0.646 | 0.715 | 0.756 |
| Raw addresses ranked after normalizing each head row | 0.544 | 0.729 | 0.768 |
| PCA and the union of the previously selected addresses | 0.560 | 0.638 | 0.605 |
| PCA and pooled greedy raw selection | 0.637 | 0.626 | 0.597 |
| Two half-prefix sums and pooled greedy raw selection | 0.693 | 0.554 | 0.473 |

Selecting the top $c$ sums of squared exact weights minimizes the sum of the two unnormalized squared coefficient errors among raw-only subsets. Normalizing the two rows gives the corresponding relative-error comparator. The pooled greedy rules select $c-2$ raw addresses after projecting out the respective pair of measurement rows. Both heads can use all selected vectors. The equal-count and half-prefix policies were investigated after the per-head PCA comparison.

The two half-prefix sums reduce projected relative RMSE by 37.44% compared with the unnormalized raw-only selector. The paired, book-stratified story-bootstrap interval is 35.89% to 38.54%. This interval conditions on the chosen model, position pattern, two books and fitted calibration basis. The bootstrap resamples complete stories within book, preserving all eight query positions and all heads together. Transfer to a different model, layer, document distribution or query position requires a new measurement.

## Reproduction

Use Python 3.12, NumPy 2.3.5 and gguf 0.19.0. The optional Hugging Face implementation cross-check also uses PyTorch 2.7.1+cpu and Transformers 4.53.3. Set `QWEN_GGUF` to the checkpoint, `LLAMA_RUNTIME` to the directory containing the b5327 CPU shared libraries and `llama-tokenize`, and `CAPTURE` to the compiled native capture utility. Its positional arguments are the GGUF file, little-endian token input and output prefix. It emits binary32 Q/K/V dumps named with the layer-zero tensor names. The full panel uses approximately 1 GiB of intermediate tensor dumps.


The following commands build the two native utilities on x86-64 Linux using matching upstream headers and shared libraries. Run them from this directory.

```sh
python fetch_model.py qwen3 qwen3.gguf
export QWEN_GGUF="$PWD/qwen3.gguf"
git clone --depth 1 --branch b5327 https://github.com/ggml-org/llama.cpp.git llama-source
curl -fL -o llama-runtime.zip https://github.com/ggml-org/llama.cpp/releases/download/b5327/llama-b5327-bin-ubuntu-x64.zip
echo '238fb5febb52600838336f2c42053b7fab59a50077ac7e24b539a7adcdc66789  llama-runtime.zip' | sha256sum -c -
unzip -q llama-runtime.zip
export LLAMA_RUNTIME="$PWD/build/bin" LD_LIBRARY_PATH="$PWD/build/bin"
for name in capture intervene; do
  c++ -O2 -std=c++20 -Illama-source/include -Illama-source/ggml/include "$name.cpp" \
    -L"$LLAMA_RUNTIME" -Wl,-rpath,"$LLAMA_RUNTIME" -lllama -lggml-base -o "$name"
done
export CAPTURE="$PWD/capture"
```

```sh
git clone https://github.com/standardebooks/arthur-conan-doyle_the-adventures-of-sherlock-holmes.git adventures
git -C adventures checkout --detach 6c94b03802c2fb2059b7f1521665a601d640f77e
git clone https://github.com/standardebooks/arthur-conan-doyle_the-memoirs-of-sherlock-holmes.git memoirs
git -C memoirs checkout --detach c66ec0e4e37f65e71bab4600d496b77388bdbc51
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py --runtime "$LLAMA_RUNTIME" --model "$QWEN_GGUF" --books adventures memoirs --out panel
python capture_panel.py --panel panel --out tensors --capture "$CAPTURE" --runtime "$LLAMA_RUNTIME" --model "$QWEN_GGUF"
python qwen_hybrid.py --panel panel --native tensors --model "$QWEN_GGUF" --output head.json --head-csv heads.csv
python shared_group.py --panel panel --native tensors --model "$QWEN_GGUF" --output group.json
python paired_by_story.py --head head.json --group group.json --output paired.json
```

Add `--delta-dir` followed by an output directory to either evaluator to export the first evaluation story in each book for a native intervention. Each array is little-endian binary32 with shape `[8,16,128]` and contains approximate minus exact prefix contribution before the output projection. The optional `check_hf.py` accepts `--model`, `--runtime`, `--capture-prefix` for a short native trace containing `kqv_out-0`, and `--out`. It checks a row of each unpacked projection against the corresponding native GGML dequantizer and reconstructs an eager Hugging Face Qwen3 attention block. On the 14-token reference the head outputs have cosine 0.99988 and relative RMSE 0.01536 against native quantized execution. The primary experiment uses the native Q/K/V captures.


## Native verification and downstream intervention

Generate an independent short prompt and a long ledger, then compare reconstructed outputs with the actual fused kernel. The short float32 KV control uses the explicit non-Flash kernel. The long fused check covers 16 heads at the first, middle and final sampled positions.

```sh
python validation_text.py validation
"$CAPTURE" "$QWEN_GGUF" validation/short.txt validation/short trace
"$CAPTURE" "$QWEN_GGUF" validation/short.txt validation/reference trace-f32
"$CAPTURE" "$QWEN_GGUF" validation/long.txt validation/long trace
python verify_capture.py validation/short
python verify_capture.py validation/reference --f32-kv
python verify_capture.py validation/long
```

For the downstream comparison, the two evaluators also export their first-layer perturbations. Each story prefills the full causal model once. Each branch rewinds all suffix KV entries and runs all layers on identical observed tokens. The intervention adds approximate minus exact prefix contribution to the native fused first-layer output at eight suffix positions. This preserves the native suffix contributions and small numerical differences between the kernels. The zero intervention must reproduce the dense logits byte for byte. These runs inspect quality given oracle attention scores. They execute dense attention and do not measure the speed of a replacement kernel.

```sh
python qwen_hybrid.py --panel panel --native tensors --model "$QWEN_GGUF" --output head.json --head-csv heads.csv --delta-dir deltas
python shared_group.py --panel panel --native tensors --model "$QWEN_GGUF" --output group.json --delta-dir deltas
python mass_controls.py --panel panel --native tensors --model "$QWEN_GGUF" --output mass.json --delta-dir deltas
python sampled_mass.py --panel panel --native tensors --model "$QWEN_GGUF" --reference-mass mass.json --output sampled.json --delta-dir deltas
for story in adventures_a-scandal-in-bohemia memoirs_the-greek-interpreter; do
  ./intervene "$QWEN_GGUF" "panel/$story.i32" 4096 "logits/$story" \
    "raw4=deltas/$story.raw4.delta.f32" "hybrid2plus2=deltas/$story.hybrid2plus2.delta.f32" \
    "group_raw=deltas/$story.group_raw.delta.f32" "group_pca=deltas/$story.group_pca.delta.f32" \
    "group_halves=deltas/$story.group_halves.delta.f32" \
    "raw_mass_rescale=deltas/$story.raw_mass_rescale.delta.f32" \
    "raw_uniform_residual=deltas/$story.raw_uniform_residual.delta.f32" \
    "raw_sparse_softmax=deltas/$story.raw_sparse_softmax.delta.f32" \
    "sample_32=deltas/$story.sample_32.delta.f32" "sample_128=deltas/$story.sample_128.delta.f32"
done
python score_intervention.py --panel panel --logits logits --output downstream.json
```

For each book the pilot uses the first story assigned to evaluation in the frozen manifest. Distributional KL and top-one agreement use all eight suffix positions per story. Teacher-forced next-token loss uses the seven continuation targets present after the first suffix token. The two stories constitute an exploratory paired test. The mass-rule and sampled-key comparisons were selected after the first head-level results. For sampled interventions the first previously fixed seed (107) is used, with the same two preselected stories. If the policies are run in separate native invocations, pass their additional logits directories to the scorer with `--additional-logits`. Overlapping branch files must agree byte for byte. The resulting KL divergence from the dense logits averaged 0.01590 nats under sparse softmax, 0.01224 with 32 sampled keys, 0.01019 with 128 and 0.00846 with exact prefix mass. [Recorded downstream results](../../docs/data/evidence-qwen-downstream.json) · [Sampled-key estimator](SAMPLED_MASS.md)


## Raw-value coefficient controls

Run the comparator on the same group addresses and distinct value-vector budgets. It evaluates ordinary sparse softmax, proportional rescaling to oracle total prefix mass and uniform addition of omitted mass. Supplying that total is an extra information channel to budget in a practical reader.

```sh
python mass_controls.py --panel panel --native tensors --model "$QWEN_GGUF" --output mass.json --delta-dir deltas
```
