# Model card · PharmaMatcher rankers

**Intended use.** Research on candidate ranking and abstention for exact pharmaceutical substance identity. The offline MVP returns an evidence-backed reference decision, a ranked suggestion for human review, or an unresolved status. Product composition, indication and clinical equivalence require separate evidence.

| Component | Inputs and scoring | Selection |
|---|---|---|
| Experiment B Features | MLP over lexical, string-shape and dense similarity features of a query and a retrieved candidate. A listwise head scores the pool and NONE. | Best Validation MRR@50 among the three trained heads. |
| E1 Gated / Fusion | Frozen multilingual retrieval channels, Train-scaled candidate features, compact learned heads. | Gated led the EN/JA Development selection. Fusion led the subsequent product pilot and was packaged in MVP. |
| MultiEncoder | EN linear 768→768 over SapBERT and JA linear 384→768 over E5-small. | English gain failed its criterion. Japanese alignment failed the directional guard. Experimental checkpoints remain local. |

**Operating characteristics.** Experiment B Features reached 0.5663 Validation MRR@50 on 500 queries. Its historical Test threshold suggested 322 of 1,000 cases at 310/322 precision. E1's selected operating point suggested 2/384 English and 90/261 Japanese Development cases at pooled precision 88/92. These denominators describe different pools, languages and selection regimes. Each additional candidate can change rank, margin and coverage. [Experiment B](../results/metrics/experiment_b.csv) · [E1 language metrics](../results/metrics/e1_languages.csv)

**Implementation and replay.** Model definitions are in [models.py](../src/entity_matching/models.py), [multilingual_v1.py](../src/entity_matching/multilingual_v1.py) and [multiencoder.py](../src/entity_matching/multiencoder.py). The seed is 567. Experiment B uses four CPU threads in the recorded run and E1 uses two. Encoder weights, tokenizer revisions, row order, scaler and PCA parameters, split and index scope must match the stage manifest. Hardware and library versions can affect numerical reproducibility. The compact distribution includes source and metrics. Inference on real queries additionally requires a compatible local bundle.

**Boundaries.** A softmax, cosine similarity or ranking margin cannot establish substance identity. Ambiguous names, salt or stereochemical differences, missing targets and sparse non-English labels can produce false suggestions or silence. The results characterize internal and source-reference benchmarks. Clinical use, automated merging and independent open-set performance fall outside the evaluated scope.

### Historical replay entry points

| Stage | Required artifacts | Entry point from the project root |
|---|---|---|
| V1–V4 | ChEMBL 37, historical pair splits and ordered embeddings | Root notebooks 01–07 in numerical order. Use the historical environment for the early notebooks. |
| Experiment B | Group-aware pair splits and the matching 56,607-row name and embedding caches | `python scripts/run_notebook_08.py --mode smoke` uses a bounded run. The saved metrics came from `--mode full`. |
| E1 | E0 full candidate cache, frozen features and candidate masks | `python scripts/train_e1.py` with the paths and settings in `configs/multilingual_e1.json` |
| MultiEncoder | Frozen E2.2, verified embedding row maps, preregistered evaluation universes and passed smoke manifest | `python scripts/train_multiencoder.py --phase en`, then `--phase ja` |
| Stable versus Expanded | Both runtime bundles, saved query representations and Development comparison cohort | `python scripts/compare_mvp_v2.py` |

These are historical entry points for an artifact-complete workspace. The fixture commands in the README exercise the code in the compact distribution. Archived numbers can be checked directly against the CSV files without training or running inference. [Pinned encoders, splits and model digests](../results/replay_manifest.json)
