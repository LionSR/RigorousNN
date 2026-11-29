# How much evidence can a long-context model recover after the question arrives?

The next experiment worth running on a long-context decoder is **estimating the attention mass of unread evidence after a question arrives**. Compare mass-corrected sparse reads with shared regional value sums at matched resident bytes, measured key/value traffic and latency. The same native Qwen3 head favored different methods depending on how the raw reader treated omitted weights. Measure whole-evidence copying and how the reader uses the recovered values in a paired decision.

[Native 4,096-token Qwen3 experiment](#a-native-4096-token-qwen3-control) · [Hard-budget copy frontiers](#a-bandwidth-estimate-with-hard-per-question-caps) · [Exact interval storage](#an-extra-read-can-change-the-storage-requirement) · [Tensor-network certificate](#a-tensor-network-alternative-with-an-observable-certificate)

## A bandwidth definition with a testable unit

Fix a workload, context length, model, resident cache limit $S$, per-question traffic limit $b$, and allowable whole-answer error $\varepsilon$. After prefill, sample an unseen question requesting $k$ fresh independent bits in order. Define **copy bandwidth** as the largest tested $k$ whose probability of returning the entire ordered payload exceeds or equals $1-\varepsilon$ under those limits. Report the tested grid, its uncertainty and whether $b$ limits each request, its mean or a latency/traffic quantile. When the maximum tested $k$ passes, the measurement gives a lower bound on this capacity. Sampling uniformly from $q$ independent symbols gives $k\log_2 q$ requested bits. A complete answer can fail even when most individual symbols are correct.

Also report the information in the terminal output, $I(Z;\hat Z\mid Q,M)$, where $Q$ is the question and $M$ the public document metadata. With balanced counterfactual assignments on a fixed document, the conditional distribution can be enumerated directly. Pair this quantity with literal correctness. An invertible but systematically wrong labeling can retain every bit. Compute equality or parity on the same operands and give an oracle reader their exact values. Those controls determine whether failure occurred in selection, copying or aggregation.

## What a trace can certify

Assign independent fair tags to public records. Freeze the payload-dependent cache, then reveal the question. Count every channel through which a tag can reach the answer. A public index can guide reads. An index built from the hidden tags itself carries payload information.

* For a question asking for the parity of a fixed set of tags, an adaptive decoder with no hidden-tag summary succeeds on exactly half the inputs where it misses a required tag. If complete evidence occurs with probability $c$, its accuracy is at most $(1+c)/2$. A decoder that aggregates correctly whenever it has all the tags attains this ceiling.
* For verbatim copying let $C$ be the event that the **whole** requested answer is right and $U$ the number of requested bits absent from the logged reads. With at most $S$ additional payload-dependent states, $\mathbb E[\mathbf 1_C 2^U]\le S$. For example, an auditor can lower-bound how much hidden information reached a correct answer using fresh independent challenge trials. The script uses simultaneous one-sided binomial limits across unread-count thresholds.
* For a uniform question chosen from all $2^n$ parities of $n$ independent bits, an arbitrary $S$-state summary followed by $r$ adaptive point reads from a question-independent bank of $L$ binary cells satisfies $p\le(1+\sqrt{S\sum_{j\le r}{L\choose j}/2^n})/2$. The table may hold precomputed functions of the input. A loop with new replies can change which addresses it reads. A softmax operation that aggregates an entire row accesses a different interface.

The question family changes the answer. With one raw-bit reread, perfect answers for *all* masks need exactly $n-\lfloor\log_2(n+1)\rfloor$ prefill bits. For *prefixes* the exact minimum with $r$ rereads is $\lfloor(n+r)/(2r+1)\rfloor$. These are all-input guarantees. The linear-cache characterization is related to systematic data structures and rigidity. The experiments below test properties of specific access policies. [Lean proofs](../RigorousNN/Autoregressive/Evidence) · [Ramamoorthy and Rashtchian, ITCS 2020](https://doi.org/10.4230/LIPIcs.ITCS.2020.35)

### An extra read can change the storage requirement

Suppose the query names *any contiguous interval* and demands its exact XOR. With one raw reread and an arbitrary nonlinear cache of $n-s$ bits, the exact feasibility threshold is $n\ge s(s+1)/2+(s\bmod 2)\lfloor(s-1)/2\rfloor$ for $1\le s\le n$. Saving zero bits is always feasible. A walk on the $s+1$ vertices of a complete graph constructs a matching cache. At $s=3$, six edges exist but an open walk needs seven steps to cover them. This accounts for the first parity correction. Each traversed edge identifies one raw coordinate. For **every even** reread budget $r$, the exact minimum is $\lfloor n/(r+1)\rfloor$. Group prefix endpoints in blocks of at most $r+1$, cache differences between block-center parities, and correct both endpoints within $r$ reads. [Exact all-length theorem](../RigorousNN/Autoregressive/Evidence/IntervalSharp.lean) · [One-read construction](../RigorousNN/Autoregressive/Evidence/IntervalTour.lean) · [Two-read construction](../RigorousNN/Autoregressive/Evidence/IntervalReread.lean)

| Independent context bits | Exact minimum cache bits with one raw reread | Exact minimum cache bits with two raw rereads |
|---:|---:|---:|
| 64 | 54 | 21 |
| 256 | 234 | 85 |
| 1,024 | 980 | 341 |
| 4,096 | 4,006 | 1,365 |

At $n=65$, the two-read optimum is 21 bits as well. Storing absolute parity checkpoints would use one more bit because the common offset cancels in an interval. These lengths illustrate the formulas. The one-read converse allows arbitrary computation between reads. It uses the fact that a one-read binary decision is affine on each prefill fiber for every requested linear form. The approximate and exact questions differ even on four bits, where a nonlinear cache can improve average accuracy. [Linearization proof](../RigorousNN/Autoregressive/Evidence/ExactOneRead.lean) · [Jukna and Schnitger, Remark 1](https://eccc.weizmann.ac.il/report/2009/008/download/)

## Retrieval of annotated evidence

Each EntailmentBank Task 2 question has a published proof with named leaf statements. We rank public fact text by BM25 using the **question alone**. We keep the first official test row per question ID, yielding 339 distinct questions from 340 proof rows. The official candidate sets contain 25 statements before identical texts are collapsed. The pooled retrieval diagnostic combines the 11,472 distinct normalized WorldTree corpus strings with **all** official test candidates, including distractors, yielding 11,997 distinct texts. This ensures that locally edited leaf text can be retrieved. The program uses the proof only for scoring and uses training proofs to select optional cache contents. [EntailmentBank data and evaluation code](https://github.com/allenai/entailment_bank/tree/daac2fdb7ab52ec3ef8f2953f59288c1edd7c2f0)

| Candidate texts | Tag cache | Reads | Mean fraction of proof leaves found | Questions with every leaf found | Oracle tagged-parity ceiling |
|---|---:|---:|---:|---:|---:|
| Official candidates | 0 bits | 8 | 59.0% | 21.8% | 60.9% |
| Official candidates | 0 bits | 16 | 81.6% | 43.7% | 71.8% |
| Pooled corpus | 0 bits | 8 | 23.8% | 5.0% | 52.5% |
| Pooled corpus | 128 bits | 8 | 34.4% | 8.0% | 54.0% |

The two coverage columns are observations on human-annotated proofs. The last column is an analytical ceiling for fresh private tags under the listed routing policy. The oracle knows which of the retrieved facts belong to the target proof. Alternate valid proofs and parametric knowledge can influence ordinary science answers. The pooled corpus is a retrieval index. Only selected evidence would be supplied to a downstream reader.

We also fit a router from the training proofs. It scores a fixed number of high-ranked facts as anchors and uses their training co-occurrences to rerank the remaining positions. At exactly eight delivered facts, the official-candidate complete counts were 74/339 for BM25, 88/339 for BM25 plus tuned training frequency, and 95/339 with co-occurrence. On the shared corpus they were 17, 16 and 22. Excluding the 16 cases whose entire normalized set of evidence texts had appeared in training, the latter two policies scored **78 vs 81 of 323 locally and 15 vs 15 of 323 in the shared corpus**. The pooled gain depends on familiar evidence combinations. A predictor reading only question ID, stem and public candidates reproduced the complete ordered selections. Graph lookups add routing work even with eight final reads. [Metadata-only predictor](../scripts/evidence_complement.py) · [Prior work on explanatory relevance](https://aclanthology.org/2021.eacl-main.15/)

## Does a frozen reader use the retrieved facts?

We run FLAN-T5-base without training on the test set. For science questions we compare no context, eight official distractors, eight BM25 facts from either candidate pool, and an eight-fact oracle that inserts proof leaves first. The reader generates up to 16 new tokens greedily. Normalized exact match and token F1 measure free answers to the stem; EntailmentBank ordinarily supplies its hypothesis when assessing a proof. On 26 questions the annotated proof has more than eight distinct leaves, so even the eight-fact oracle cannot supply the entire proof. Some answers can also be elicited from pretrained knowledge. [EntailmentBank paper](https://aclanthology.org/2021.emnlp-main.585/) · [FLAN-T5-base model card](https://huggingface.co/google/flan-t5-base)

For 338 questions with at least two distinct proof leaves, the evaluator chooses two operand texts after retrieval. Each fact receives a red or blue marker. The reader is told the two fact texts and decides whether the markers match. We flip one marker in each pair of trials. When an operand is missing, the invisible marker is flipped; the reader gets the identical prompt with the opposite truth and scores exactly 50% on those pairs. The strongest oracle gives just the two marker values. On visible pairs an unchanged prediction still gets one of two instances correct. A change in the correct or reversed direction scores two or zero. This finite-sample decomposition applies even when different prompts share a document. [Paired audit theorem](../RigorousNN/Autoregressive/Evidence/CounterfactualPairs.lean) · [Reader script](../scripts/evidence_reader.py)

On the 339 free-response science questions, exact matches were 14 with no facts, 21 with eight distractors, 45 with pooled BM25, 64 with local BM25, 68 with local graph reranking and 87 with up to eight oracle proof facts. The corresponding mean token F1 scores were .103, .146, .228, .311, .339 and .413. On the counterfactual marker task, giving the eight oracle facts makes **both targets visible in all 338 question pairs**. The model got 342/676 answers correct (50.59%). Giving just the two operand colors yielded **676/676**. The difference isolates difficulty binding the supplied fact identities to their markers and comparing them in this prompt. [All scored conditions](data/evidence-science-reader.json)

We additionally joined the 339 question IDs to the original ARC Easy or Challenge validation options. All stems and correct answer texts matched exactly. The reader chooses among the original options in their supplied order, using single-token letter scores. With no facts it answered **178/339** correctly. With the eight local BM25 facts it answered **275/339** correctly. On matched questions there were 109 gains and 12 losses, a difference of 28.6 percentage points (paired question-bootstrap 95% interval 23.0–34.2). In the 265 cases missing at least one annotated leaf, the figures were **139/265 vs 205/265**. Real science answers can benefit from partial evidence, pretrained knowledge and the answer options. The exact missing-tag ceiling applies to the separate balanced counterfactual task. The FLAN collection includes ARC task families. [ARC dataset](https://allenai.org/data/arc) · [FLAN task list](https://github.com/google-research/FLAN/blob/main/flan/v2/constants.py) · [Multiple-choice runner](../scripts/evidence_arc_choices.py)

Across all seven choice conditions the correct counts were 178 closed-book, 220 with eight nonproof distractors, 220 with eight pooled BM25 facts, 275 with eight local BM25 facts, 279 with the frequency-adjusted local ranker, 279 with the local graph, and 308 with the eight-fact oracle. Equal pooled and distractor totals concealed 47 paired gains and 47 paired losses. The eight-fact oracle gained 37 answers and lost four compared with local BM25. [Complete choice results](data/evidence-arc-choices.json)

Holding the training-frequency score and read budget fixed isolates the effect of adding co-occurrence. The frequency-adjusted lexical ranker and graph ranker each answered **279/339** ARC questions correctly, with two gains and two losses on the same questions (paired question-bootstrap 95% interval for the difference, −1.18 to +1.18 percentage points). Complete annotated proofs increased from 88 to 95. On all seven newly completed proofs, the scored answer retained its previous correctness. The graph intervention improved the retrieval metric on this test set without a measured net gain in the reader’s answers.

We also generated tables of distinct box IDs with random red/blue values. Each length has eight independently sampled documents, each tested with all four assignments to two fixed positions. The reader sees **every record**. Compare asking about equality directly with asking about each color separately and computing equality externally. The latter costs two encoder passes. A separate single-prompt task selects the highest-probability ordered two-color prefix by summing the two token log probabilities under the Hugging Face FLAN-T5 convention. The original question names the earlier position first. At two records, reversing only the two ID mentions in the equality question takes the same model from 32/32 to 16/32, illustrating the importance of prompt-order controls. [Controlled-length script](../scripts/evidence_reader_length.py)

| All-visible records | Input tokens | Earlier / later color correct | One ordered pair correct | Direct equality correct | Equality from two full queries |
|---:|---:|---:|---:|---:|---:|
| 2 | 23–34 | 32/32 and 32/32 | 16/32 | 32/32 | 32/32 |
| 16 | 105–118 | 32/32 and 32/32 | 10/32 | 17/32 | 32/32 |
| 64 | 392–404 | 32/32 and 30/32 | 9/32 | 16/32 | 30/32 |
| 256 | 1524–1541 | 32/32 and 32/32 | 7/32 | 16/32 | 32/32 |


At 256 records, both single-address reads were correct on every assignment, yet the direct comparison always answered yes. The single two-color prefix retained 0.069 bits about the true ordered pair under the pooled finite distribution, versus 2.000 bits across the two single-color answers. Each length uses different randomly sampled layouts. The right panel uses the pooled output distribution and the left panel resamples documents within length for descriptive 95% intervals.

![Direct equality, split lookup and empirical information retained by FLAN-T5-base](assets/evidence-reader-boxes.png)

### Joint prompts and reusable document states

The standard FLAN encoder sees both the document and the question. We separately froze the document *before* revealing the question, using the same weights and token sequences. In one treatment the new question tokens can attend to the cached document keys and values at every encoder layer. In a second they are encoded separately. In both cases the decoder attends to every final document and question vector. A separately recomputed encoder mask verified the first treatment numerically. This changes the attention pattern of a pretrained bidirectional encoder and therefore tests that particular reader's reliance on joint encoding.

With 16 visible records, native joint encoding copied each requested color correctly in **32/32** trials. After freezing the document and allowing question tokens to read every cached layer, the corresponding counts were **15/32 and 16/32**. At 64 and 256 records each was 16/32 in this treatment. At 256 the largest retained encoder state occupied 116,812,800 bytes when all-layer keys and values were kept, or 4,672,512 bytes using final document vectors only. These counts cover resident float32 encoder tensors. The decoder makes its own reads. A causal language model trained for native prefix reuse requires a separate evaluation. [Late-question runner](../scripts/evidence_reader_prefill.py) · [All box lengths, scores and empirical information](data/evidence-reader-boxes.json)

### A native causal-decoder copy test at 4,099 tokens

We tested Q4_K_M Qwen3-0.6B using its embedded chat template and native causal KV cache. We calibrated the one-color prompt on a different pair of record IDs, froze it, and tested all four red/blue assignments on one held-out ledger. The same two IDs and questions were tested at both lengths. On 76-token prompts with only the two records, the two separately requested colors were jointly correct on **4/4 assignments** and their responses carried both source bits. Adding 447 distractors gave 4,099-token prompts, with the two source tags at zero-based token positions 2,451 and 3,459. The decoder always returned red for either ID. Joint recovery was **1/4**, and the two responses carried **0 bits** under the four balanced assignments. Length, distractor load and source positions changed together. This is an individual controlled example. A population-wide context threshold would require many independent ledgers. [All matched responses](data/evidence-qwen-ledger.csv)

A separate two-record wording asked whether the colors were *identical*. On two distinct pairs of IDs the model read both colors correctly on 4/4 assignments and compared the literal color words correctly on 4/4. Direct equality by ID gave the same “yes” response on every assignment (2/4). Literal comparisons shared their wording across the two ID pairs. A letter-format SmolLM2-135M-Instruct control produced constant read responses at both the short and the 4,101-token ledger, including the two-record control. Prompt and answer format therefore matter even before testing length. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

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

### Charging the router for its information

We repeated the comparison without exposing the true attention row to the router. The most restricted route gets only the character ID and position at each visible slot, including the current query. Position-and-character prototypes for deeper-layer keys and queries are fitted on the calibration text; all held-out Q and K activations can be erased before routing. Every method receives four value vectors per head and fits unrestricted real least-squares coefficients, which may be signed. The four-raw rule takes the four largest estimated coordinates in magnitude. This evaluates a replacement head readout. These values are the frozen model's actual, contextualized layer values.

| Value allocation with the same token-ID router | Relative RMSE on actual prefix outputs | Resident value vectors across 12 heads | Value vectors read per head and query |
|---|---:|---:|---:|
| Four raw | 52.08% | 288 | 4 |
| Two cached, two raw | 39.15% | 312 | 4 |
| Per-head split chosen on development windows | **36.77%** | **280** | 4 |
| Four cached | 49.86% | 48 | 4 |

We reserved 57 of the 285 calibration windows for choosing the split per head, then refit on all 285 before the original 31-window evaluation. One head chose an all-cache allocation, which permits discarding its raw value buffer. The selected layout needs 35,840 resident value bytes vs 36,864 for four raw reads in native float64. Both consume 512 logical value bytes per head and query. The router also consults a mean of 28.5 one-byte token IDs and 3,776 bytes of shared query/key prototypes per head and query. These are distinct from index lookup time, coefficient computation, prefill work and physical device traffic. The experiment compares reconstruction at frozen heads. End-to-end decode quality and accelerator latency are open measurements.

We then froze the same allocation and calibration on a second text. The panel contains 1,024 disjoint 32-character windows, 256 from each chronological quarter. Each window's nine contiguous 24-character substrings are absent from the checkpoint's supplied text. Across 98,304 head-query rows, the token-ID-only errors were 51.00% for raw values, 37.92% for two plus two, **35.29%** for the original per-head allocation, and 47.94% for cached values. The locked allocation reduced the sum of actual squared output errors against raw-only on all 1,024 windows. Against the fixed two-plus-two rule it improved 1,009 windows. Both panels are character-level English literary text and share the same frozen checkpoint. [External-panel script](../scripts/evidence_router_transfer.py)

If the full query is given for free and keys still use token-ID lookup, the same four allocations give 48.70%, 34.76%, 31.92%, and 47.16%. A different control using only the current query and its position gives 69.52% at two cached plus two raw values. The projection theorem separates squared error from the read addresses chosen and from estimating the coefficients on those addresses. [Restricted-key experiment](../scripts/evidence_key_routing.py) · [Allocation validation](../scripts/evidence_router_allocation.py) · [Error decomposition](../RigorousNN/Autoregressive/Evidence/RouterErrorBudget.lean)

### A native 4,096-token Qwen3 control

We extracted the actual first-layer rotated queries and keys and the native projected values of Q4_K_M Qwen3-0.6B with llama.cpp. Each of eight calibration and eight separately held-out Sherlock Holmes stories supplies 4,096 prefix tokens and eight real continuation positions. At each continuation we retain the entire causal softmax denominator, including previous continuation tokens, and approximate the prefix contribution. The mean probability mass on the prefix was 47.92%. The resulting 1,024 held-out rows cover 16 query heads and eight KV groups. Each pair of query heads shares a KV group.

With four logical vector reads per query head, restricting the approximation to four raw positions gave 73.71% relative head-output RMSE and 77.84% relative RMSE after the first layer’s output projection. Two principal-component measurements fitted per KV group and two raw positions gave 65.68% and 62.26%. Relative worst-case coefficient error moved in the opposite direction, from 54.36% to 58.05%. The realized errors use the trained model’s values. The worst-case error permits arbitrary unit-norm values.

In a second, exploratory comparison, each pair of heads gets exactly the same number of **distinct value vectors** under every method, including shared measurements. Across 512 group/query pairs the budgets were four on 20, five on 138 and six on 354. Both heads can use everything fetched for the group. The raw control selects shared coordinates by the sum of their two squared attention weights. The last row stores one sum for each half of the prefix and uses the remaining reads for jointly selected raw positions.

| Allocation at the same per-query group budget | Head-output relative RMSE | Relative RMSE after the output projection |
|---|---:|---:|
| Shared raw positions | 71.47% | 75.56% |
| Two fitted measurements plus shared raw positions | 63.80% | 60.49% |
| Two fixed half-prefix sums plus shared raw positions | **55.44%** | **47.27%** |

The fixed sums had lower projected error than the zero-fill shared raw rule on all eight stories. The raw alternative that normalizes the two weight rows before ranking scored 76.82%. All methods in this experiment receive the true attention scores to select coordinates and estimate signed coefficients. The hybrid keeps all raw values and two extra vectors per KV group. The experiment matches distinct value reads, while the resident storage, cost of obtaining the weights, and HBM traffic require separate accounting. The short token-ID-only experiment above tests address inference on a smaller model. [Original per-head results](data/evidence-qwen-first-layer.json) · [Matched group results](data/evidence-qwen-shared.json) · [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B)

A follow-up held the selected raw positions **and the returned value vectors** exactly fixed, changing only the coefficients. The original raw rule implicitly assigned zero to every omitted coordinate. A sparse softmax over the chosen prefix keys and the available suffix gave 41.19% projected relative RMSE. Rescaling the selected weights to the **oracle total prefix mass** gave 34.72%. Distributing the omitted mass equally across the selected positions gave **32.18%**, below the two fixed sums on all eight stories. For this last rule the pre-projection head error was 59.76%, above the 55.44% obtained with the sums. The ranking depends on which output is measured. The two mass-preserving rules need the total prefix mass; a deployable system must estimate or compute it within the key budget. The sparse softmax can use just the selected and suffix logits once addresses have been chosen. [Exact coefficient rules](../scripts/evidence_qwen/mass_controls.py) · [Per-story mass controls](data/evidence-qwen-mass.json)

We then estimated the omitted partition sum from a uniform sample of **unselected keys**, while keeping the same oracle-selected value addresses fixed. For $M$ omitted positions and $m$ samples, the estimator sums the sampled exponentiated logits and multiplies by $M/m$. Selected keys and the visible suffix are scored directly. This gives an unbiased partition-sum estimate; the normalized attention estimate is a ratio. The two query heads reuse each sampled key. Each raw value budget stays unchanged. Across eight fixed random seeds, projected relative RMSE was **35.24% with 8 sampled keys, 33.81% with 32, and 32.71% with 128**, compared with 41.19% for sparse softmax and 32.18% for the oracle mass correction. Mean absolute prefix-mass error fell from .1568 for sparse softmax to .0710, .0451 and .0257. At 128, this costs 128 extra key-vector reads and 256 extra 128-dimensional dot products per group and query. Seven of eight stories improved over sparse softmax; the pre-projection head RMSE was higher for the sampled rules. These are logged computational operations with full-score address selection. [Estimator and validation](../scripts/evidence_qwen/sampled_mass.py) · [Per-seed and per-story results](data/evidence-qwen-sampled-mass.json)

Lean gives an exact criterion for the mass correction. Let $m$ be the omitted attention mass, $u$ its weighted mean value, $v$ the arithmetic mean of the selected values, and $P$ the first-layer output projection (or any linear map). Holding the retained weights fixed, distributing the true omitted mass changes the projected residual from $mPu$ to $mP(u-v)$. At $m>0$ the correction improves the output exactly when $Pv$ is closer to $Pu$ than zero is. Estimating $m$ by $\hat m$ adds a term bounded by $|m-\hat m|\,\lVert Pv\rVert$. This identifies an error that extra key probes can address and another that depends on which values were retrieved. [Finite-set identity and projected criterion](../RigorousNN/Autoregressive/Evidence/RouterErrorBudget.lean)

![Matched read budgets for six Qwen3 readouts, showing pooled and individual-story errors](assets/evidence-qwen-readouts.png)

A separate implementation reconstructed the pinned native full-attention output on all 16 heads at selected positions. Relative RMSE on a 14-token probe was $3.08\times10^{-7}$ for the float32 reference kernel and $2.59\times10^{-4}$ for the fused kernel with FP16 KV. On a separate 6,134-token ledger the fused-kernel discrepancy was 0.552%. The panel uses native binary32 Q, K and V, accumulates scores and softmax in float64, and stores the cached value measurements in binary32. [Native capture and verification](../scripts/evidence_qwen)

### Does the approximation survive the rest of the decoder?

We reused the native 4,096-token prefix of the first held-out story in each book, rewound its suffix cache for each branch, and added the measured error at the first layer before its output projection. Every subsequent layer ran normally on the same eight observed continuation tokens per story. All dense and zero-change replay logits agreed bit for bit across three independent prefill runs for each story. With the same selected raw values, mean KL divergence from the original next-token distribution was **0.01590 nats for ordinary sparse softmax, 0.01224 for 32 sampled keys, 0.01019 for 128, and 0.00846 with oracle mass**. Both stories showed this ordering. Grouped raw reads with zero-filled weights gave 0.03887 nats, and fixed half-prefix sums plus raw gave 0.01453.

There are 16 next-token distributions and 14 observed next-token targets in this pilot. At 32 and 128 probes the mean negative log likelihood on the observed targets was 3.694 and 3.600 nats, compared with 3.669 for sparse softmax and 3.705 for the dense model. This small sample supports a statement about fidelity to the original decoder on these continuations. The intervention leaves dense computation in place and does not measure accelerator savings. The sampled comparison uses the first of the eight predetermined seeds. [Per-story downstream outcomes](data/evidence-qwen-downstream.json) · [Native intervention and numerical replay](../scripts/evidence_qwen/README.md)

## Repeated reads and routing errors

A controlled NumPy experiment trains a bilinear key/query alignment on 32-record single-hop problems. It freezes that map, repeatedly applies the same head to fresh permuted pointer tables, and requests the parity of four distinct terminal bits. A public hash index groups bipolar keys. An expanding index also visits neighboring buckets when the first bucket has no nearby public key. Each test seed uses disjoint synthetic documents. The terminal-address oracle supplies the exact addresses for the same four targets.

With 8,192 records, three pointer hops, one random flipped coordinate in each starting 32-coordinate key, and 1,152 questions across 72 documents and three fitted maps, a single-bucket softmax scored 60.4% and covered every terminal payload on 23.1% of questions. The expanding index and full softmax both scored 100% on these draws. They used means of 246 and 131,072 participating value rows per four-target question respectively, including the intermediate steps. Public hash construction, key-score computations, duplicate visits and HBM byte traffic have different costs. The script reports key scores and repeated logical value-row visits separately. Earlier hops update pointers independently of the payload bits, so the terminal value supports identify the possible payload dependencies in this particular circuit.

The number of flipped address coordinates matters. With zero flips, both index policies copied all four payloads on every trial. With two flips the expanding index produced an exact ordered copy on 83.0% and dense softmax on 98.3%, although dense attention touched every terminal row. The 32-by-33 linear associative state and its least-squares variant, which use their precomputed state without rereading raw records, copied all four correctly on 8.8% and 6.1% with one flip. These last figures benchmark the two explicit feature maps in the simulator.

Varying the number of independent terminal payloads in the same 8,192-record workload gives a copy-width curve. Each entry averages 1,152 questions across the same 72 documents; question sets at different widths are sampled separately. Per-bit accuracy of the narrow index stays between 83.8% and 85.0%.

| Requested bits | Narrow index, whole answer correct | Expanding index, whole answer correct | Expanding index, mean participating value rows | Expanding index, mean keys scored |
|---:|---:|---:|---:|---:|
| 1 | 85.0% | 100% | 60.0 | 95.8 |
| 2 | 70.0% | 100% | 123.8 | 195.3 |
| 4 | 49.8% | 100% | 246.1 | 389.9 |
| 8 | 25.6% | 100% | 494.4 | 779.2 |
| 16 | 5.7% | 99.9% | 976.1 | 1,547.1 |

At a 95% whole-copy target, 16 bits passed in this expanding-index simulation with a budget of 1,000 *mean logical value-row visits*. It also consumed the reported key scores and used the public index. At width 16 the narrow index spent 566.8 value-row visits. Its probability of getting all bits correct fell despite individual-bit accuracy of 84.4%.

### A bandwidth estimate with hard per-question caps

A separate evaluation fixes one pretrained alignment, allows at most **1,500 participating value rows and 2,400 key scores per question**, and marks every over-budget answer as a failure. It samples one ordered request on each of 512 new independent 8,192-record documents. Each request exposes its first $k$ distinct endpoints for every width from 1 through 32, with three pointer hops and a one-coordinate error in each starting address. Rows revisited at later hops count again. The budgets and new document seed were fixed before this evaluation after examining the earlier mean-cost curves.

At a 95% whole-copy target, the expanding index has a **95% confidence interval of 19–20 payload bits per question** under these caps. It passed both caps and copied all bits on 499/512 documents at width 19, 488/512 at width 20, and 468/512 at width 21. The single-bucket reader passed on 427/512 even at width one; its corresponding interval is 0–0. The result is conditional on the fixed learned map, synthetic document distribution and specified open index. Both request types use the same prefill representation. Physical device bytes depend on the memory implementation.

![Copy width under two hard logical access caps in 512 independent synthetic documents](assets/evidence-copy-frontier.png)

The shaded probability bands cover all reported width-specific rates simultaneously. At widths 19–21 the expanding reader returned every bit correctly on all 512 documents before enforcing resource limits. At width 20 all 24 failures exceeded the value-row limit, including one that also exceeded the score limit. For the single-bucket reader all 85 failures at width one were incorrect bits within budget. [Per-width counts and confidence limits](data/evidence-bandwidth.json)

The shared prefixes make success monotone in $k$. For the true frontier $B$, an inferred lower endpoint above $B$ requires a false positive at $B+1$, and an upper endpoint below $B$ requires a false negative at $B$. We invert one-sided Clopper–Pearson tests, allocating the total 5% error across two tails and two readers. This supplies simultaneous coverage for the two bandwidth intervals. Simultaneous intervals for all 64 individual success rates give the wider range 18–21 for the expanding index. The Lean proof checks the nested-success and threshold-inversion step. The script evaluates binomial bounds numerically. [Bandwidth experiment](../scripts/evidence_bandwidth.py) · [Frontier proof](../RigorousNN/Autoregressive/Evidence/BandwidthFrontier.lean)

### How much does knowing the address format buy?

The 19–20-bit result depends on the truncated-key bucket reader. The synthetic workload hands the decoder one noisy 32-coordinate address per requested fact. On the same 512 documents, a full-key dictionary returned every one of 32 requested bits on every document, with 128 value visits per question. It looks up the complete aligned address and, on a miss, all 32 one-bit neighbors. Empty lookups, repeated value reads and candidate reranks are counted. For a correct singleton, its row can be returned immediately. The source independently certifies positive sign margin on all bipolar queries for this trained map. [Dictionary control](../scripts/evidence_fullkey_dictionary.py) · [Lean sign theorem](../RigorousNN/Autoregressive/Evidence/DictionaryAlignment.lean)

* With uniform distinct keys and a fixed request/flip plan independent of them, the probability that any of $k$ noisy targets has a competing public key at Hamming distance at most one is at most $k(n-1)d/(2^d-1)$. Clean pointer hops can then be iterated exactly. For the explicit full-key reader under 2,400 abstract key operations and 1,500 value visits, the 95%-target frontier is exactly **64** when every candidate is scored and **66** when singletons return directly. At 66, collision-free success has probability at least 99.597%. At 67, even staying under the key cap has probability at most 0.0128%. [Counting and hop proofs](../RigorousNN/Autoregressive/Evidence/PublicDictionary.lean) · [Exact accounting](../RigorousNN/Autoregressive/Evidence/DictionaryCost.lean)
* Actual open-addressing slots give different experimental thresholds. With the singleton shortcut, a 96 KiB half-full index gives 25–26 bits and a 192 KiB quarter-full index gives 47 bits using intervals protected jointly across the dictionary and multi-index comparisons. Both add the same 33,792-byte packed value table. These estimates count each inspected slot and each candidate dot score. They leave the physical cache-line accesses and latency open. [Full-key counts](data/evidence-dictionary.json)
* A more economical alternative indexes two disjoint 12-bit portions of the 32-bit key. A single flipped bit leaves at least one portion intact. The reader scans the two posting lists, checks candidate full keys, and charges each accessed directory endpoint, posting, packed key and candidate dot score. Its 81,924-byte index includes the packed keys. On **512 fresh documents**, sampled after choosing the scheme, the 95%-target frontier was **70–71 complete payload bits**. The outcomes were 507/512 at 70, 492/512 at 71 and 458/512 at 72. This is a specialization of multi-index hashing with a measurable copy workload. [Width-specific counts](data/evidence-multi-index.json) · [Executable control](../scripts/evidence_mih_dictionary.py) · [Block coverage proof](../RigorousNN/Autoregressive/Evidence/PublicDictionary.lean) · [Norouzi, Punjani and Fleet](https://doi.org/10.1109/TPAMI.2013.231)

These counting units have different byte widths and arithmetic costs. The growing question supplies $k$ encoded addresses. The fitted alignment is shared, and aligning the $4k$ queries is outside the key cap. A semantic reader must derive addresses from the question. Public identifiers make this a control for that part of the problem. [Recounting the original readers including directory lookups](../scripts/evidence_bucket_accounting.py)

This controlled setting grants a public address codebook. A router scoring contextualized keys may consume information that already encodes the answer. For a precise round comparison, give each of $B$ documents $K$ independent labels and a uniform pointer. In one round the policy may preselect $k$ raw labels per document. It learns the pointers after that selection and may pool the replies. With $S$ joint prefill states, the fraction of contexts on which **all $B$ possible document requests** succeed is at most $S((1+k/K)/2)^B$. Two sequential reads can follow a pointer and then fetch its label. A separate distortion theorem treats mean single-request error. The general upper construction uses a fixed codebook whose preprocessing can be expensive. An unrestricted dense head can inspect the context when assigning its weights. [Two-round result](../RigorousNN/Autoregressive/Evidence/TwoHopRound.lean) · [QUEST](https://proceedings.mlr.press/v235/tang24l.html) · [SCBench](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a540b17fb2295c736d5afd6c507acf66-Abstract-Conference.html)

## A tensor-network alternative with an observable certificate

Suppose a Born matrix-product model with bond dimension $D$ divides its sequence between a prefix and a continuation. For any finite prefix panel, the sum over disjoint continuation events of the maximum conditional probability over prefixes is at most $D$. This gives a certificate from output probabilities even when the phases of the amplitude representation are unknown. Sampling the most likely token alone can conceal the requirement. [Born cut proof](../RigorousNN/Autoregressive/Evidence/BornCopy.lean)

On the same public trained decoder, 4,096 distinct 27-character prefixes from a separate public text were checked to be absent from the text supplied with the checkpoint. The observed lower bounds on the required cut dimension were 28, 73 and 83 for one, three and six continuation characters. The computation uses model probabilities and disjoint prefix events, retaining the probability of every valid unexpanded prefix event. The Lean theorem certifies the mathematical implication. Checkpoint probabilities were evaluated numerically. This is a second research direction with a concrete measurement on a short-context model. [Replication script](../scripts/evidence_born_cut.py) · [Pinned probe text](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)

The guarantee also covers approximation. On $k$ chosen prefixes a measured disjoint-event score $W$ implies $D\ge W-k\delta$ for a uniform conditional total-variation budget $\delta$. At six continuation characters, a 210-prefix panel yields $W=63.5984$. Every Born model within TV 0.05 on all these prefixes therefore needs **bond at least 54**. With TV 0.10 a 132-prefix witness gives **at least 45**. Panels may be chosen after evaluating the target because this is a deterministic representational condition. Numerical evaluation uses stored floating-point probabilities. [Stability theorem](../RigorousNN/Autoregressive/Evidence/BornCopy.lean)

## Universal approximation and looped computation

For a normalized document embedding and a normalized query embedding with a dot-product readout, $L$ distinct Walsh-parity questions under uniform documents can have common signed margin at most $1/\sqrt L$. A feature for each question attains it; even unlimited embedding dimension leaves this norm budget intact. Increasing width can represent the signs exactly while still giving small margins. This is a robustness question for a particular late-query readout. A general decoder with additional access to stored records has a different interface. [Margin theorem and attaining embeddings](../RigorousNN/Autoregressive/Evidence/Margin.lean) · [Existing UAT results](../RigorousNN/FNN/UATVariants.lean)

For a looped Transformer, resource claims require explicit writable state, precision and new addresses per round. The repository's Turing simulation parametrizes its rollout horizon. Its stack representation also quantifies the separation between signals differing deep in the stack. Comparing a fixed sequence of reads with pointer-dependent reads at equal total cost connects this simulation question to a trained model. [Looped scalar interpreter](../RigorousNN/Autoregressive/LoopedScalarInterpreter.lean) · [Stack precision](../RigorousNN/Autoregressive/StackPrecision.lean) · [Two-hop evidence theorem](../RigorousNN/Autoregressive/Evidence/TwoHopRound.lean)

A second obstruction applies to a full-mask, permutation-equivariant loop with writable records. If $n_g$ binary records in each metadata class $g$ share the same encoding map, the query output can distinguish at most $\prod_g(n_g+1)$ histograms at any number of tied iterations. Consequently at most that many binary documents can be reconstructed in full. Distinct positional features and directional masks can distinguish records inside a class. [Native loop theorem](../RigorousNN/Autoregressive/Evidence/CollisionStack.lean)

The earlier 65,536-site tensor example instantiates a separate theorem at $d=16$, hence $n=2^{16}$. The graph-state family is parameterized by $d\ge2$. The displayed length makes its certified error and bond-dimension exponents concrete. It is independent of a language model's context window. [Parameterized theorem and numerical corollary](../RigorousNN/Autoregressive/DeBruijnState.lean)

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
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_key_routing.py attention-model > key-routing.json
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_router_allocation.py attention-model > head-allocations.json

git clone https://github.com/karpathy/char-rnn.git character-probes
git -C character-probes checkout --detach 6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_router_transfer.py attention-model character-probes > transfer.json
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_born_cut.py attention-model character-probes --tv 0.01 0.05 0.10 0.20 > born-cut.json

for seed in 113 119 127; do
  for noise in 0 1 2; do
    OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_routes.py --seed "$seed" --flips "$noise" \
      --documents 24 --queries 16 --lengths 32 128 512 2048 8192 > "routes-$seed-$noise.csv"
  done
  for count in 1 2 4 8 16; do
    OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_routes.py --seed "$seed" --flips 1 \
      --documents 24 --queries 16 --lengths 8192 --depths 3 --facts "$count" > "width-$seed-$count.csv"
  done
done
```

The frozen reader accepts the official TorchText FLAN-T5-base weights and converts parameter names to Hugging Face's T5 implementation at load time. All tensors are checked during loading. The checkpoint SHA-256 is `6138776ddfd940be37e54de8de7d2aee19f658fb267565d8b67e2f11ee7ac786`. The tokenizer SHA-256 is `d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86`. Evaluations used CPU PyTorch 2.7.1, Transformers 4.53.3 and SentencePiece. On a calibration prompt the converted one-step logits agreed with native TorchText to a maximum absolute difference of $1.7\times10^{-6}$ after accounting for its positive logit scale. Single-token argmax is invariant to that scale. The joint score uses the Hugging Face convention and compares two-token prefixes before EOS.

```sh
curl -fLO https://download.pytorch.org/models/text/t5.flan.base.generation.pt
curl -fLO https://download.pytorch.org/models/text/t5_tokenizer_base.model
ckpt=t5.flan.base.generation.pt
sp=t5_tokenizer_base.model
python3 scripts/evidence_complement.py --train "$data_root/dataset/task_2/train.jsonl" \
  --eval-public "$data_root/dataset/task_2/test.jsonl" \
  --corpus "$data_root/supporting_data/worldtree_corpus_sentences_extended.json" --out graph-manifest.json
python3 scripts/evidence_reader.py --checkpoint "$ckpt" --sentencepiece "$sp" \
  --eval "$data_root/dataset/task_2/test.jsonl" \
  --corpus "$data_root/supporting_data/worldtree_corpus_sentences_extended.json" --output reader.csv
python3 scripts/evidence_reader.py --checkpoint "$ckpt" --sentencepiece "$sp" \
  --eval "$data_root/dataset/task_2/test.jsonl" --graph-manifest graph-manifest.json \
  --corpus "$data_root/supporting_data/worldtree_corpus_sentences_extended.json" --output graph-reader.csv
python3 scripts/evidence_reader_length.py --checkpoint "$ckpt" --sentencepiece "$sp" --output boxes.csv
python3 scripts/evidence_reader_length.py --checkpoint "$ckpt" --sentencepiece "$sp" \
  --lengths 2 --tasks two --reverse --output reversed-equality.csv
python3 scripts/evidence_reader_prefill.py --checkpoint "$ckpt" --sentencepiece "$sp" \
  --lengths 2 16 64 256 --modes conditioned separate --output late-reader.csv
python3 scripts/evidence_reader_summary.py --reader reader.csv graph-reader.csv --boxes boxes.csv
```

The hard-cap confirmation is a separate sample. The ARC runner accepts both the original AI2 nested JSONL layout and the public Hugging Face JSON export. Supply the two Easy/Challenge validation files in their original option order.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_bandwidth.py --trials hard-cap-trials.csv --output hard-cap.json
python3 scripts/evidence_arc_choices.py --checkpoint "$ckpt" --sentencepiece "$sp" \
  --eval "$data_root/dataset/task_2/test.jsonl" --corpus "$data_root/supporting_data/worldtree_corpus_sentences_extended.json" \
  --arc ARC-Easy-validation.jsonl ARC-Challenge-validation.jsonl --graph-manifest graph-manifest.json \
  --modes closed local8 graph_local8 prior_local8 oracle8 distractors8 pooled8 --output arc-choices.csv
```

The following commands replay the public-address alternatives. The independent full-key and multi-index runs each generate a new 512-document sample. The bucket-accounting command takes the original hard-cap trials file.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_fullkey_dictionary.py independent full-key.json --rows full-key.csv
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_mih_dictionary.py independent multi-index.json --rows multi-index.csv
OPENBLAS_NUM_THREADS=1 python3 scripts/evidence_bucket_accounting.py hard-cap-trials.csv bucket-costs.json
```

The text coverage and metadata-only graph predictor use the standard library. The character-decoder and synthetic routing experiments use NumPy. For i.i.d. randomized copy trials with fresh payloads and questions from a fixed workload, the auditor accepts an `all_correct,unread_bits` CSV and a prespecified maximum number of requested bits. It requires SciPy. [Cache audit](../scripts/evidence_cache_audit.py)

## Decision for a long-context model

Current systems already combine query-aware sparsity, key projection, subspace compression or sparse reconstruction. The research contribution to test is whether a byte-matched design preserves *the specific combination of independent evidence named by a late question*. An exact scalar head error and an end-to-end decoding success rate are different measurements. [QUEST](https://proceedings.mlr.press/v235/tang24l.html) · [ShadowKV](https://arxiv.org/abs/2410.21465) · [S⁴R](https://arxiv.org/abs/2608.00528)

A positive result should survive a new-context, new-proof-pattern split and a router that pays for keys, positions and score computation. Record per-query prefill reuse, resident bytes, device-memory read bytes, and elapsed decode time at specified context and batch sizes. Report the endpoint oracle and the effect of swapping the order of two semantically interchangeable operands. These controls test whether an apparent gain travels from address selection through aggregation to a correct answer.

Compare dense attention, a fixed-size linear state, ordinary sparse softmax, raw reads with estimated missing mass, and shared regional measurements plus selective raw rereads. Include oracle-mass and oracle-address runs to locate the cost of each inference problem. Match resident cache bytes and measured per-query K/V traffic, and account separately for the routing index and score computation. Use the same fresh questions and counterfactual edits in each condition. Measure whole-answer accuracy, complete evidence coverage, oracle-endpoint performance, and decode latency. The upstream FlashAttention cost model supplies explicit traffic terms for dense and blocked attention. Instrument the sparse index and its physical memory transactions separately. [Traffic model](../RigorousNN/NN/AttentionCost.lean)

If providing the exact terminal evidence closes the gap, improve the read policy. If the reader still fails with that evidence, test the aggregation or recurrent computation itself. This experiment can identify which model change would help on a particular workload. [RULER](https://arxiv.org/abs/2404.06654) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Copying mechanisms](https://proceedings.mlr.press/v235/jelassi24a.html)
