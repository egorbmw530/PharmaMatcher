# Dataset card · PharmaMatcher E2.2

**Unit of identity.** Each entity represents an exact substance. A name record can be attached to a substance through an explicit reference chain. Parent, stereoisomer and salt relationships affect grouping and negative eligibility. Trade names, products, interventions and combinations require their own scope. The historical English corpus used ChEMBL 37. E2.2 extended the registry with source-specific identity and language evidence.

| Language | Registered names | ML-eligible names | Verified eligible groups |
|---|---:|---:|---:|
| English | 61,466 | 43,830 | 8,836 |
| Japanese | 11,521 | 7,081 | 4,754 |
| Chinese | 1,963 | 1,150 | 381 |
| Russian | 3,473 | 0 | 0 |

A group may appear in several languages. Across 22,971 entities there are 79,744 positive and 166,647 negative pairs. Train / Development / Test contain 63,798 / 15,420 / 526 positives. Model-specific eligibility further reduces these counts. E2.2 Test is frozen. The separately frozen international v2 Holdout also remains reserved. International v1 processed records have superseded alias grouping and are historical diagnostics. [Language summary](../results/metrics/e22_languages.json) · [Pair summary](../results/metrics/e22_pairs.json)

**Evidence and leakage.** Train mining is restricted to Train groups. Hidden-alias retrieval masks equivalent names across all channels. Japanese provider mappings, Chinese automated crosswalks, public source claims and project adjudication are distinct evidence levels. Project-adjudicated gold labels total zero. The evaluation cannot establish independence from encoder pretraining. Scripts, name counts and group counts should be reported together when comparing languages.

**PM-02 extension.** DrugCentral supplied structural anchors in PM-02A. PM-02B required a full structural key plus a corroborating ChEMBL ID or validated UNII bridge for Wikidata. Weak local names remain review candidates. The 11 additional EN–EN negatives belong to a separate strict-identity corpus and may share an E2.2 group. They require two distinct exact entities and evidence of a typed GSRS relationship or a defined stereochemical difference. [Expansion summary](../results/metrics/expansion.json)

**Redistribution.** The historical source notices record ChEMBL CC BY-SA 3.0, KEGG JST CC BY-SA 4.0, TFDA OGDL 1.0 and source-specific provider terms. Wikidata statements and labels use CC0. openFDA records carry exceptions in the agency's terms. Applicability of the declared DrugCentral terms to the supplied snapshot and derivatives needs review. Bulk depositor synonyms, book glossaries and Russian product sources have unresolved reuse conditions. The portfolio contains aggregate results. Anyone reconstructing the corpus needs the original notices, attribution and access rights for each input. [Input manifest](../results/source_manifest.json)
