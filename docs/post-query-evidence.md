# How much evidence can a long-context model recover after the question arrives?

The next experiment worth running on a long-context decoder is a **shared linear value cache plus a few query-dependent rereads**. Choose the allocation per layer on calibration documents. At a fixed cache size and measured decode traffic, test whether the router can recover every piece of evidence a new question needs. Give the reader the correct terminal records in a paired control. This distinguishes an address-selection failure from an error made with the evidence already present.

## What a trace can certify

Assign independent fair tags to public records. Freeze the payload-dependent cache, then reveal the question. Count every channel through which a tag can reach the answer. A public index can guide reads. An index built from the hidden tags itself carries payload information.

* For a question asking for the parity of a fixed set of tags, an adaptive decoder with no hidden-tag summary succeeds on exactly half the inputs where it misses a required tag. If complete evidence occurs with probability $c$, its accuracy is at most $(1+c)/2$. A decoder that aggregates correctly whenever it has all the tags attains this ceiling.
* For verbatim copying let $C$ be the event that the **whole** requested answer is right and $U$ the number of requested bits absent from the logged reads. With at most $S$ additional payload-dependent states, $\mathbb E[\mathbf 1_C 2^U]\le S$. For example, an auditor can lower-bound how much hidden information reached a correct answer using fresh independent challenge trials. The script uses simultaneous one-sided binomial limits across unread-count thresholds.
* For a uniform question chosen from all $2^n$ parities of $n$ independent bits, an arbitrary $S$-state summary followed by $r$ adaptive point reads from a question-independent bank of $L$ binary cells satisfies $p\le(1+\sqrt{S\sum_{j\le r}{L\choose j}/2^n})/2$. The table may hold precomputed functions of the input. A loop with new replies can change which addresses it reads. A softmax operation that aggregates an entire row accesses a different interface.

The question family changes the answer. With one raw-bit reread, perfect answers for *all* masks need exactly $n-\lfloor\log_2(n+1)\rfloor$ prefill bits. For *prefixes* the exact minimum with $r$ rereads is $\lfloor(n+r)/(2r+1)\rfloor$. These are all-input guarantees. The linear-cache characterization is related to systematic data structures and rigidity. The experiments below test properties of specific access policies. [Lean proofs](../RigorousNN/Autoregressive/Evidence) · [Ramamoorthy and Rashtchian, ITCS 2020](https://doi.org/10.4230/LIPIcs.ITCS.2020.35)

### An extra read can change the storage requirement

Suppose the query names *any contiguous interval* and demands its exact XOR. With one raw reread and an arbitrary nonlinear cache of $m$ bits, saving $s=n-m$ bits requires $s(s+1)/2\le n$ when $m\le n$. A constructive walk on the $s+1$ vertices of a complete graph attains this saving whenever $n\ge s(s+1)/2+(s\bmod 2)\lfloor(s-1)/2\rfloor$ for $s\ge1$. Each traversed edge identifies one raw coordinate. Two raw rereads admit the simpler construction that stores the parity of every third prefix and corrects each endpoint. [One-read converse](../RigorousNN/Autoregressive/Evidence/IntervalOneRead.lean) · [One-read construction](../RigorousNN/Autoregressive/Evidence/IntervalTour.lean) · [Two-read construction](../RigorousNN/Autoregressive/Evidence/IntervalReread.lean)

| Independent context bits | Exact minimum cache bits with one raw reread | Exact minimum cache bits with two raw rereads at these lengths |
|---:|---:|---:|
| 64 | 54 | 21 |
| 256 | 234 | 85 |
| 1,024 | 980 | 341 |
| 4,096 | 4,006 | 1,365 |

The two-read lower bound is $\lfloor n/3\rfloor$, which agrees with the construction at all four displayed lengths. These lengths illustrate the formulas. The one-read converse allows arbitrary computation between reads. It uses the fact that a one-read binary decision is affine on each prefill fiber for every requested linear form. The approximate and exact questions differ even on four bits, where a nonlinear cache can improve average accuracy. [Linearization proof](../RigorousNN/Autoregressive/Evidence/ExactOneRead.lean) · [Jukna and Schnitger, Remark 1](https://eccc.weizmann.ac.il/report/2009/008/download/)

## Retrieval of annotated evidence

Each EntailmentBank Task 2 question has a published proof with named leaf statements. We rank public fact text by BM25 using the **question alone**. We keep the first official test row per question ID, yielding 339 distinct questions from 340 proof rows. The official candidate sets contain 25 statements before identical texts are collapsed. The pooled retrieval diagnostic combines the 11,472 distinct normalized WorldTree corpus strings with **all** official test candidates, including distractors, yielding 11,997 distinct texts. This ensures that locally edited leaf text can be retrieved. The program uses the proof only for scoring and uses training proofs to select optional cache contents. [EntailmentBank data and evaluation code](https://github.com/allenai/entailment_bank/tree/daac2fdb7ab52ec3ef8f2953f59288c1edd7c2f0)

| Candidate texts | Tag cache | Reads | Mean fraction of proof leaves found | Questions with every leaf found | Oracle tagged-parity ceiling |
|---|---:|---:|---:|---:|---:|
| Official candidates | 0 bits | 8 | 59.0% | 21.8% | 60.9% |
| Official candidates | 0 bits | 16 | 81.6% | 43.7% | 71.8% |
| Pooled corpus | 0 bits | 8 | 23.8% | 5.0% | 52.5% |
| Pooled corpus | 128 bits | 8 | 34.4% | 8.0% | 54.0% |

The two coverage columns are observations on human-annotated proofs. The last column is an analytical ceiling for fresh private tags under the listed routing policy. The oracle knows which of the retrieved facts belong to the target proof. Alternate valid proofs and parametric knowledge can influence ordinary science answers. The pooled corpus is a retrieval index. Only selected evidence would be supplied to a downstream reader.

## A trained attention head with a shared value cache

For a fixed row $p$ of attention weights and a unit-ball scalar value vector $v$, keep $Av$ and allow $r$ additional coordinates. The exact minimax error for predicting $p^\top v$ is the distance from $p$ to the best span of the rows of $A$ and $r$ coordinate vectors. The lower bound follows the adaptive trajectory on zero input and tests the two signs of an unseen residual. Projection realizes the same error. The result gives an objective that can be measured on attention traces. [Matrix theorem](../RigorousNN/Autoregressive/Evidence/HybridValueMinimax.lean) · [Native attention instance](../RigorousNN/Autoregressive/Evidence/Dense.lean)

We tested a public three-layer character decoder with 12 heads and a 32-character context. Each window contains a 24-character prefix and eight query positions. A per-head SVD cache is calibrated on 285 windows, then held fixed for the 31 disjoint evaluation windows and 2,976 rows. The comparison holds cached measurements plus raw scalar reads at four per query. The shared basis, full attention row and raw-address choices are available to the geometry calculation. A deployment would also pay for deriving those addresses. [Pinned model and weights](https://github.com/batuhne/transformer-from-scratch/tree/d72624da3b5f858c59a7dc688d0550dbd0de660e)

| Cached measurements | Raw reads | Mean relative worst-case value error | Relative RMSE on actual prefix contributions |
|---:|---:|---:|---:|
| 0 | 4 | 22.84% | 38.24% |
| 1 | 3 | 18.35% | 33.20% |
| 2 | 2 | **14.93%** | **17.20%** |
| 3 | 1 | 17.89% | 18.96% |
| 4 | 0 | 30.59% | 40.20% |

The first layer accounts for much of the aggregate gain. At a total budget of two, the hybrid actual-output RMSE was 49.28%, compared with 48.77% for two raw reads. Sequence length, layer and access budget are therefore experimental variables. This test holds keys and queries fixed and measures one head's prefix contribution. Next-token effects require an end-to-end evaluation.

## Repeated reads and routing errors

A controlled NumPy experiment trains a bilinear key/query alignment on 32-record single-hop problems. It freezes that map, repeatedly applies the same head to fresh permuted pointer tables, and requests the parity of four distinct terminal bits. A public hash index groups bipolar keys. An expanding index also visits neighboring buckets when the first bucket has no nearby public key. Each test seed uses disjoint synthetic documents. The terminal-address oracle supplies the exact addresses for the same four targets.

With 8,192 records, three pointer hops, one random flipped coordinate in each starting 32-coordinate key, and 1,152 questions across 72 documents and three fitted maps, a single-bucket softmax scored 60.4% and covered every terminal payload on 23.1% of questions. The expanding index and full softmax both scored 100% on these draws. They used means of 246 and 131,072 participating value rows per four-target question respectively, including the intermediate steps. Public hash construction, key-score computations, duplicate visits and HBM byte traffic have different costs. The script reports key scores and repeated logical value-row visits separately. Earlier hops update pointers independently of the payload bits, so the terminal value supports identify the possible payload dependencies in this particular circuit.

This controlled setting grants a public address codebook. A router scoring contextualized keys may consume information that already encodes the answer. For a precise round comparison, give each of $B$ documents $K$ independent labels and a uniform pointer. In one round the policy may preselect $k$ raw labels per document. It learns the pointers after that selection and may pool the replies. With $S$ joint prefill states, the fraction of contexts on which **all $B$ possible document requests** succeed is at most $S((1+k/K)/2)^B$. Two sequential reads can follow a pointer and then fetch its label. A separate distortion theorem treats mean single-request error. The general upper construction uses a fixed codebook whose preprocessing can be expensive. An unrestricted dense head can inspect the context when assigning its weights. [Two-round result](../RigorousNN/Autoregressive/Evidence/TwoHopRound.lean) · [QUEST](https://proceedings.mlr.press/v235/tang24l.html) · [SCBench](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a540b17fb2295c736d5afd6c507acf66-Abstract-Conference.html)

## A tensor-network alternative with an observable certificate

Suppose a Born matrix-product model with bond dimension $D$ divides its sequence between a prefix and a continuation. For any finite prefix panel, the sum over disjoint continuation events of the maximum conditional probability over prefixes is at most $D$. This gives a certificate from output probabilities even when the phases of the amplitude representation are unknown. Sampling the most likely token alone can conceal the requirement. [Born cut proof](../RigorousNN/Autoregressive/Evidence/BornCopy.lean)

On the same public trained decoder, 4,096 distinct 27-character prefixes from a separate public text were checked to be absent from the text supplied with the checkpoint. The observed lower bounds on the required cut dimension were 28, 73 and 83 for one, three and six continuation characters. The computation uses model probabilities and disjoint prefix events, retaining valid events when the beam does not expand them. The Lean theorem certifies the mathematical implication. Checkpoint probabilities were evaluated numerically. This is a second research direction with a concrete measurement on a short-context model. [Replication script](../scripts/evidence_born_cut.py) · [Pinned probe text](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)

## Reproduction

The exact small-instance frontier needs Python's standard library. At four input bits and one cached bit it exhausts 32,768 binary partitions up to a swap of the state labels, and optimizes adaptive decisions by dynamic programming. At one reread the best linear and unrestricted uniform accuracies are respectively 13/16 and 53/64. At two rereads both are exact. [Frontier script](../scripts/evidence_frontier.py)

```sh
python3 scripts/evidence_frontier.py --bits 4
git clone https://github.com/allenai/entailment_bank.git entailment-data
git -C entailment-data checkout --detach daac2fdb7ab52ec3ef8f2953f59288c1edd7c2f0
data_root=entailment-data/data/public_dataset/entailment_trees_emnlp2021_data_v2
python3 scripts/evidence_entailmentbank.py --train "$data_root/dataset/task_2/train.jsonl" \
  --eval "$data_root/dataset/task_2/test.jsonl" \
  --corpus "$data_root/supporting_data/worldtree_corpus_sentences_extended.json" > evidence.csv

git clone https://github.com/batuhne/transformer-from-scratch.git attention-model
git -C attention-model checkout --detach d72624da3b5f858c59a7dc688d0550dbd0de660e
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_hybrid_rows.py attention-model > value-rows.json

git clone https://github.com/karpathy/char-rnn.git character-probes
git -C character-probes checkout --detach 6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_born_cut.py attention-model character-probes > born-cut.json

for seed in 113 119 127; do
  for noise in 0 1 2; do
    OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_routes.py --seed "$seed" --flips "$noise" \
      --documents 24 --queries 16 --lengths 32 128 512 2048 8192 > "routes-$seed-$noise.csv"
  done
done
```

The natural-text coverage experiment uses the standard library. The two model experiments use NumPy. For i.i.d. randomized copy trials with fresh payloads and questions from a fixed workload, the auditor accepts an `all_correct,unread_bits` CSV and a prespecified maximum number of requested bits. It requires SciPy. [Cache audit](../scripts/evidence_cache_audit.py)

## Decision for a long-context model

Compare dense attention, a fixed-size linear state, raw top-$k$ retrieval and shared linear measurements plus selective raw rereads. Match resident cache bytes and measured per-query K/V traffic, and account separately for the routing index and score computation. Use the same fresh questions and counterfactual edits in each condition. Measure whole-answer accuracy, complete evidence coverage, oracle-endpoint performance, and decode latency. If providing the exact terminal evidence closes the gap, improve the read policy. If the reader still fails with that evidence, test the aggregation or recurrent computation itself. This experiment can identify which model change would help on a particular workload. [RULER](https://arxiv.org/abs/2404.06654) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Copying mechanisms](https://proceedings.mlr.press/v235/jelassi24a.html)
