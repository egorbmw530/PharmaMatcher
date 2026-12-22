# Recovering hidden drug aliases across languages

## Question and evidence

A pair classifier receives two names chosen in advance. A linker receives one name and must find its substance in an index of competing forms. We examined three possible points of failure: the dictionary may have no eligible alias left, retrieval may miss an available target, or the reranker may assign a higher score to a competing entity. Each failure needs a different intervention.

The numbers below come from saved runs. PM-00 reconciled notebooks, configurations and exported metrics, including the distinction between 59,669 cleaned reference names and the 56,607 names represented in the original pair embeddings. This retrospective uses historical Validation and Development results for model selection. The previously inspected English Test provides descriptive results. The reserved multilingual holdout and independent Test were not opened for this retrospective. [Metric provenance](../results/metrics/sources.json)

## Data and protocol

The initial English cohort selected 16,784 ChEMBL 37 entities with clinical phase at least one. Parent relationships and full InChIKey matches define groups kept together across the historical 70/15/15 split. Exact identity uses the substance ID. A related ID within a group can represent a different form. The international branch introduced Japanese source mappings and conditional Chinese crosswalks. E2.2 inherited group assignments and added identity, provenance and equivalence checks. It contains 63,798 positive Train pairs, 15,420 Development pairs and 526 Test pairs. Several pairs may share an entity or a group. [Dataset card](dataset_card.md) · [Pair counts](../results/metrics/e22_pairs.json)

In hidden-alias evaluation the system excludes the query and its normalized equivalents before scoring candidates. The multilingual protocol also removes script and romanization equivalents. Known-exact lookup measures dictionary coverage. Typo tests perturb a known name, while index-absent cases test refusal. These scenarios answer different questions. In Experiment B, vocabulary, feature scaling, PCA and TF-IDF fit on Train. The system mines training negatives within Train and retrieves evaluation candidates without access to the true ID.

For a query whose first correct rank is $r$, Recall@K counts $r \le K$ and MRR@K contributes $1/r$ if $r \le K$, otherwise zero. The denominator includes retrieval misses. Conditional rank-one recall divides by queries whose target entered the pool. Group-macro MRR weights each entity group equally. Language-macro MRR weights the selected languages equally. Suggestion precision divides correct suggestions by all suggestions. Coverage divides all suggestions by all queries.

## English experiments

| Stage | Objective and representation | Historical outcome |
|---|---|---|
| V1 | Shared 768→256→128 projection of BiomedBERT vectors. Margin-one contrastive loss draws positive pairs together and penalizes negatives inside the margin. | Validation ROC-AUC 0.6194, F1 0.6748. |
| V2 | Siamese projection and 14 pair features feed an MLP trained with binary cross-entropy on logits. | Validation ROC-AUC 0.8553, F1 0.7846. CatBoost achieved 0.8236 and 0.7645. |
| V3 | 768→512→256→128 projection with GELU, L2 normalization and supervised contrastive loss at temperature 0.07. | Validation retrieval MRR rose from 0.1766 for frozen BiomedBERT to 0.3272. |
| V3.1 | Mined hard negatives from Train concentrate updates on confusing nearby entities. | MRR reached 0.3368, R@1 rose from 0.296 to 0.306. |
| Frozen SapBERT and PCA | Cosine ranking in the original space and a 128-dimensional Train-fit projection. | Validation MRR 0.4626 and 0.4637. |
| V4 | A residual MLP augments the PCA projection. The loss combines supervised contrastive learning with pairwise similarity distillation at weight 5. | The saved residual output layer had zero weights and bias. The exported index differed from PCA by at most 3.58 × 10⁻⁷. Validation MRR remained 0.4637. |

For supervised contrastive learning, each anchor maximizes the log softmax of temperature-scaled cosine similarities to its positive representations against the eligible batch. Hard-negative mining changes which competitors enter this denominator. This helped BiomedBERT substantially on this cohort. The stronger frozen SapBERT baseline left little evidence for adding the V4 residual. At the V2 pair threshold 0.413647, historical Test precision was 0.7079 and recall was 0.8931 across 19,104 pairs. At 0.9 they were 0.9771 and 0.2820. These operating points describe supplied pairs. [Pair validation](../results/metrics/pair_validation.csv) · [Pair test](../results/metrics/pair_test.csv) · [Retrieval](../results/metrics/english_retrieval.csv)

## Experiment B: retrieving before reranking

Character TF-IDF and SapBERT/PCA each retrieve a bounded list. Reciprocal rank fusion sums $1/(c+r_j)$ over channels that return each entity at rank $r_j$. The rerankers share the resulting top 50. Features combines dense cosine with lexical signals including edit distance, affixes, digit agreement and n-gram overlap. CharCNN learns character embeddings and pools convolutions of widths one through five. Full joins the two branches. Masked listwise cross-entropy minimizes the negative log probability of the target among candidates plus NONE. Natural retrieval misses supervise NONE.

| Model | Validation R@1 | Validation MRR@50 | Historical Test MRR@50 |
|---|---:|---:|---:|
| TF-IDF | 0.474 | 0.5180 | 0.5433 |
| RRF | 0.484 | 0.5333 | 0.5738 |
| CharCNN | 0.478 | 0.5151 | 0.5446 |
| Features | **0.534** | **0.5663** | 0.5974 |
| Full | 0.524 | 0.5606 | 0.5987 |

The run used 6,000 Train, 500 Validation and 1,000 historical Test queries, AdamW at 0.001, batch 16 and up to 15 epochs with patience four. Features won on Validation. The full model's Test advantage over Features was 0.0013 MRR. Pool recall was 0.668 on Validation and 0.686 on Test, so 166 and 314 queries respectively could never receive a correct top-ranked candidate. On Test, Features suggested 322 links, including 310 correct and 12 false, and declined 678 queries. [Complete results and denominators](../results/metrics/experiment_b.csv)

## Multilingual ranking and alignment

E0 prepared frozen retrieval channels and common candidate pools. E1 trained seven compact heads on 1,067 eligible Train queries across three fixed batch orders. Weighted masked cross-entropy includes NONE. The primary order used 384 English and 261 Japanese Development queries for selection. Chinese (125 queries) was diagnostic after selection. On the common pool, frozen Features achieved English/Japanese MRR@100 of 0.4336/0.0207 and multilingual E5 achieved 0.3593/0.6693. A reranker powerful on English strings could discard good candidates recovered across scripts.

Fusion reached 0.4091/0.7921 and Gated reached 0.4209/0.7868. Gated won the original language-macro selection (0.6039), although the paired interval against Fusion included zero. At the selected global operating point, 88 of 92 suggestions were correct across 645 queries. Only two English queries received a suggestion. In the later product pilot, Fusion led on group-macro MRR (0.3633 versus 0.2983 for Gated). MVP v1 shipped the Fusion head for suggestions under that pilot protocol. [E1 head comparison](../results/metrics/e1_selection.csv) · [Language metrics](../results/metrics/e1_languages.csv)

E3 specified a contrastive MultiEncoder. E4 trained a 768→768 English projection over frozen SapBERT with multi-positive InfoNCE, temperature 0.07, 32 groups × two views and 27,848 eligible EN–EN Train pairs. On 500 split-local English Development queries, its gain over raw SapBERT was 0.0021 group-macro MRR (bootstrap 95% interval −0.0016 to 0.0065). The English anchor remained the identity mapping. E5 then learned a Japanese 384→768 projection from frozen multilingual E5-small onto that anchor, using 19,070 eligible EN–JA and 406 JA–JA pairs. No epoch satisfied the directional guard.

| Split-local hidden-alias direction | Queries | Frozen E5 MRR | MultiEncoder MRR |
|---|---:|---:|---:|
| EN→JA | 315 | 0.3422 | 0.1352 |
| JA→EN | 500 | 0.7745 | 0.3126 |
| JA→JA | 500 | 0.1265 | 0.1283 |

Removing equivalent aliases left 414 of 500 JA→JA queries without an eligible target name. The JA→EN collapse occurred even though the English index had an available target for all 500. These results separate a coverage problem from a failure of learned alignment. “E5” names both a project stage and a pretrained encoder family. [Direction-level metrics](../results/metrics/multiencoder.csv)

## MVP index expansion and failure analysis

MVP v1 used a reference drawn from eligible Train and Development records. MVP v2 broadened the dictionary and added an Expanded neural index of 89,462 names alongside the 51,770-name Stable scope. Retrieval takes the maximum eligible alias score per entity before selecting distinct entities. More aliases can change the best-scoring competitor even when the query vector and ranker stay fixed.

![Fusion ranking on matched Development queries in the two index scopes](../results/figures/index_scope.png)

Both frozen E5 and Fusion lost MRR@50 in all three languages on the same 1,244 hidden-alias queries. Japanese Fusion also lost R@50, from 0.494 to 0.446. On a separate set of 179 English team examples, expanded reference evidence increased confirmations from 112 to 123. Dictionary coverage and hidden-alias ranking therefore need separate acceptance tests. Similar names for related forms and the number of aliases per competitor are candidate explanations. The audit established the direction of change and left causality open. A three-query CPU runtime sample measured median Fusion latency of 2.44 s (v1) and 3.38 s (v2), including a cold first request. The sample is too small for a production latency estimate. [Index comparison](../results/metrics/index_comparison.csv) · [Runtime measurements](../results/metrics/cpu_runtime.csv)

## Source expansion and decision to close

PM-02A audited seven supplied files. Matching full structural keys yielded 3,275 E2.2 entities with an unambiguous external anchor. The conditional ceiling of seven Russian and 25 Chinese Train names required further checking. PM-02B examined FDA GSRS and targeted Wikidata records for 320 Train entities. GSRS linked 2,875 distinct entities and Wikidata linked 233, with 198 in common. GSRS chemical name language tags yielded no RU or ZH names. Wikidata returned complete records for 253 of 327 discovered QIDs before rate limiting. Text overlap with existing references supplied no independent primary attestations. Of 215 same-connectivity candidates, 11 qualified as English negatives under the separate strict-identity contract. [Expansion outcomes](../results/metrics/expansion.json)

The next meaningful gain requires independently attested local names across more groups. The evidence base has zero project-adjudicated gold labels, no eligible Russian training names, conditional Chinese mappings and unknown encoder pretraining overlap. A CPU-only machine with 16 GiB installed RAM supported cached encoders and small learned heads. Another round of projection tuning would consume compute and revisit previously inspected Development cohorts without resolving identity uncertainty. Active development ended at this point.

## Experiments left open

A future multilingual **bi-encoder** could fine-tune the text encoders on adjudicated alias pairs and evaluate retrieval on newly frozen groups. The project implemented Siamese models and learned projections over frozen representations. End-to-end multilingual transformer tuning remained prospective. A **cross-encoder** scoring query and candidate jointly inside a fixed top-K pool remained prospective as well. A **weak-supervision label model** could estimate agreement and dependence between sources using an adjudicated subset. Existing weak labels form a review queue. Finally, empirical suggestion thresholds could be compared with **probability calibration** on held-out reviewed decisions, reporting reliability and coverage separately by language and entity form. No independently validated probability of substance identity was delivered.
