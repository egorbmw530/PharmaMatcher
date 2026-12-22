# PharmaMatcher

PharmaMatcher is a research project on multilingual pharmaceutical entity linking. Given a drug name, trade name or development code, it retrieves candidate substances and ranks them for review. A salt, stereoisomer and parent compound can share much of a name while requiring distinct identifiers. For this task, an incorrect confident link can be more costly than an unanswered query.

The work follows one question from English pair classification to multilingual search: **can a model recover the exact substance when the query alias is hidden from the dictionary?** The project includes trainable Siamese projections, a character CNN, listwise rerankers, frozen biomedical encoders and a CPU inference prototype. Active development has ended. The evaluation supports research comparisons on the documented cohorts.

## How a name becomes a suggestion

```mermaid
flowchart LR
    Q[Input name] --> N[Normalize and preserve script]
    N --> D[Evidence-backed dictionary]
    D -->|Unique eligible link| C[Confirmed reference link]
    N --> R[Lexical and frozen dense retrieval]
    R --> P[Pool distinct candidate entities]
    P --> F[Score candidates and NONE]
    F --> S[Ranked suggestions for review]
    F --> U[Unresolved]
    D -->|Conflict or ambiguity| U
```

The prototype keeps the supporting source and the evidence level with each decision. Similarity scores can order suggestions. Confirmation requires an eligible reference link or human adjudication.

## What the experiments found

| Experiment and evaluation population | Comparison | Result |
|---|---|---|
| English retrieval, historical Validation | BiomedBERT → supervised contrastive projection → hard-negative training | MRR 0.1766 → 0.3272 → 0.3368. Frozen SapBERT reached 0.4626. |
| Experiment B, 500 hidden English aliases, Validation | Reciprocal rank fusion (RRF) → feature reranker | MRR@50 0.5333 → **0.5663**. The correct entity entered the pool for 334/500 queries. |
| E1, 384 English and 261 Japanese Development queries | Frozen multilingual E5 → Fusion → Gated | Language-macro MRR@100 0.5143 → **0.6006** → 0.6039. |
| MultiEncoder, 500 Japanese queries against English, Development | Frozen E5 → learned alignment | MRR fell from 0.7745 to 0.3126. The projection failed the adoption criterion. |
| MVP, identical 500 Japanese hidden aliases, Development | Stable → Expanded index, fixed Fusion model | MRR@50 fell from 0.3733 to 0.3287. |

Each row compares methods within its own protocol. The [research report](docs/research_report.md) gives the objectives, losses, denominators, error analysis and selection decisions. Unrounded aggregate tables and their historical source paths are in [results/metrics](results/metrics).

## Data and multilingual coverage

```mermaid
flowchart LR
    A[Source records] --> B[Check identifiers and exact form]
    B --> C[Attach name evidence and reuse terms]
    C -->|Eligible| D[Group-aware split]
    C -->|Ambiguous or weak| E[Review queue]
    D --> F[Train-only mining]
    D --> G[Freeze evaluation queries]
    G --> H[Hide equivalent aliases before retrieval]
```

E2.2 contains 78,423 name records for 22,971 entities. Its 52,061 ML-eligible names comprise 43,830 English, 7,081 Japanese and 1,150 Chinese records. Russian had 3,473 registry records and zero eligible names. PM-02B linked 2,910 existing entities to external records and added 11 English strict-identity negatives. The search yielded 93 Russian and 207 Chinese weak candidates new to eligible Train coverage. **It produced zero verified new cross-language positives.** Confirming a substance identifier and verifying a local name for that exact substance require different evidence. [Dataset card](docs/dataset_card.md)

## Read or reproduce

| Location | Contents |
|---|---|
| [src/entity_matching](src/entity_matching) | Candidate retrieval, learned models, evaluation and offline inference |
| [configs](configs) and [scripts](scripts) | Research protocols, training and data preparation entry points |
| Numbered notebooks at the repository root | Data preparation and EDA (01), pair models (02–04), contrastive training and mining (05–07), ranking and multilingual evaluation (08–14) |
| [tests](tests) | Synthetic fixtures for retrieval, masking, ranking and evidence handling |
| [docs](docs) and [results](results) | Research report, cards, aggregate metrics, figure and input provenance |

The tables and chart can be inspected without downloading data or installing ML libraries. For the offline fixture tests, start in the project root with a Python 3.10 environment. The recorded CPU environment used Python 3.10.22. The dependency files pin direct dependencies. A fresh installation also depends on platform-specific wheel availability.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_pharmamatcher.py
python -m unittest discover -s tests -p test_evaluation.py
```

Historical V1/V2 notebook dependencies are recorded separately in `requirements-legacy.txt`. A full replay requires the matching licensed inputs, encoder revisions and local artifacts for that stage. [Restoration manifest](results/source_manifest.json) · [Model card](docs/model_card.md)

## Scope and next questions

The historical English Test had already been inspected. The independent frozen holdout was reserved. The sources provide conditional identity labels, and overlap with encoder pretraining is unknown. The most informative next experiment would pair independently reviewed multilingual aliases with a fixed, leakage-checked retrieval pool before testing end-to-end encoder training or confidence calibration.
