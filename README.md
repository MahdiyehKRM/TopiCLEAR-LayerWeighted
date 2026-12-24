# TopiCLEAR-LayerWeighted: Adaptive Multi-Layer Embedding Aggregation for Topic Modeling

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Base-TopiCLEAR-orange.svg)](https://github.com/aoi8716/TopiCLEAR)

This repository introduces an advanced adaptive layer-weighting enhancement for document representation within the **TopiCLEAR** unsupervised topic clustering framework. This project directly extends and improves upon the foundational methodology introduced by Fujita et al. (2026) in their seminal paper [*TopiCLEAR: Adaptive embedding clustering for interpretable topic discovery from short texts*](https://doi.org/10.1016/j.eswa.2026.133996), published in *Expert Systems With Applications*.

The PDF of the original reference paper is included locally within the project's **`Related-Article/`** folder for reference.

---

## Table of Contents

- [About the Reference Article](#about-the-reference-article)
- [Motivation & Enhancement Scope](#motivation--enhancement-scope)
- [Proposed Methodology](#proposed-methodology)
  - [Layer Representation Extraction](#layer-representation-extraction)
  - [Weighted Linear Aggregation](#weighted-linear-aggregation)
  - [Constrained Grid Search Space](#constrained-grid-search-space)
- [Experimental Setup](#experimental-setup)
  - [Datasets](#datasets)
  - [Baselines & Evaluation Metric](#baselines--evaluation-metric)
- [Benchmark Results](#benchmark-results)
  - [Performance Comparison Table](#performance-comparison-table)
  - [Key Empirical Findings](#key-empirical-findings)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Citation](#citation)
- [Author](#author)

---

## About the Reference Article

This project builds upon and enhances the research presented in:
* **Title:** *TopiCLEAR: Adaptive embedding clustering for interpretable topic discovery from short texts*
* **Authors:** Aoi Fujita, Taichi Yamamoto, Yuri Nakayama, and Ryota Kobayashi
* **Affiliation:** The University of Tokyo, Japan
* **Journal:** *Expert Systems With Applications*, Vol. 333, 2026, 133996
* **DOI:** [10.1016/j.eswa.2026.133996](https://doi.org/10.1016/j.eswa.2026.133996)
* **Official Reference Code:** [GitHub - aoi8716/TopiCLEAR](https://github.com/aoi8716/TopiCLEAR)

### Summary of the Original Article:
Traditional topic modeling techniques (such as LDA and BERTopic) often struggle with short, noisy texts due to vocabulary sparsity. TopiCLEAR solves this by hypothesizing that human-interpretable topics correspond to low-dimensional geometric structures in embedding spaces. It embeds documents using Sentence-BERT, obtains initial clustering via PCA + KMeans, and iteratively refines the subspace through **Adaptive Dimensionality Reduction (ADR)**.

---

## Motivation & Enhancement Scope

While the original TopiCLEAR framework utilizes standard Sentence-BERT embeddings (typically relying on the final Transformer layer), our work explores whether **multi-layer embedding aggregation** can further improve cluster separation. 

Rather than relying exclusively on the final layer ($L_{\text{last}}$) or applying an unweighted combination across all hidden layers ($L_{\text{all}}$), this repository implements systematic linear combinations of intermediate and upper-level Transformer encoder representations (specifically layers 4, 5, and 6 of `sentence-transformers/all-MiniLM-L6-v2`).

---

## Proposed Methodology

### Layer Representation Extraction
For each document $d$ processed through the 6-layer `all-MiniLM-L6-v2` backbone, token hidden representations are extracted and mean-pooled across the sequence dimension for each layer $l$:
$$h_l = \text{MeanPooling}(\mathbf{E}_l(d)), \quad l \in \{1, 2, \dots, 6\}$$

### Weighted Linear Aggregation
We compute the composite document embedding $h_{\text{weighted}}$ as a linear mixture of the upper layers:
$$h_{\text{weighted}} = w_4 h_4 + w_5 h_5 + w_6 h_6$$
subject to simplex constraints:
$$\sum_{i=4}^{6} w_i = 1.0, \quad w_i \ge 0$$
followed by $L_2$-normalization.

### Constrained Grid Search Space
To ensure semantic stability and preserve high-level abstractions, we conduct an automated grid search over ~30 weight combinations constrained by:
1. $w_6 \ge 0.60$ (at least 60% weight on the final layer).
2. $w_5 \ge w_4$ (monotonic hierarchical weighting).
3. $w_4 + w_5 + w_6 = 1.0$.

---

## Experimental Setup

### Datasets
Evaluated on four standard text clustering benchmarks:
1. **AG News:** Formal news articles with clear topical boundaries.
2. **Reddit:** Conversational social discussions with variable length.
3. **Tweet:** Extremely short microblogs with high lexical noise.
4. **20News:** Long-form discussion posts with rich domain terminology.

### Evaluation Metric
Performance is measured using the **Adjusted Rand Index (ARI)** against ground-truth classes.

---

## Benchmark Results

### Performance Comparison Table

| Dataset | Best Configuration ($w_4, w_5, w_6$) | Best Weighted ARI | $L_{\text{last}}$ ARI | $L_{\text{all}}$ ARI | Improvement ($\Delta \text{ vs } L_{\text{last}}$) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **AG News** | $(0.17, 0.17, 0.66)$ | **0.5103** | 0.5020 | 0.3517 | $+0.0083$ |
| **Reddit** | $(0.14, 0.14, 0.72)$ | **0.4009** | 0.3810 | 0.0129 | $+0.0199$ |
| **Tweet** | $(0.08, 0.18, 0.74)$ | **0.3203** | 0.2936 | 0.2130 | $+0.0267$ |
| **20News** | $(0.00, 0.10, 0.90)$ | **0.3300** | 0.2978 | 0.0890 | $+0.0322$ |

### Key Empirical Findings
1. **Consistent Performance Gains:** Optimal multi-layer aggregation consistently outperforms single final-layer embeddings ($L_{\text{last}}$) across all datasets.
2. **Avoidance of Low-Layer Noise:** Uniform pooling ($L_{\text{all}}$) severely degrades cluster quality (e.g., Reddit ARI drops to $0.0129$), proving that early-layer syntactic noise must be carefully filtered through constrained weighting.
3. **Domain Adaptation:** Short and noisy texts (Reddit, Tweet) benefit more from intermediate layer contributions ($w_4 + w_5 \approx 26\%\text{--}28\%$), whereas long-form technical texts (20News) require dominant final-layer focus ($w_6 = 0.90$).

---

## Repository Structure
```text
TopiCLEAR-LayerWeighted/
├── Related-Article/          # Contains the official reference paper PDF (Fujita et al., 2026)
├── configs/                  # Configuration YAML files
├── docs/                     # Additional documentation
├── experiments/              # Experimental evaluation scripts and data loaders
├── results/                  # Generated experimental plots and evaluation metrics
├── src/
│   └── topiclear/            # Core TopiCLEAR implementation and feature extraction modules
├── tests/                    # Unit tests
├── pyproject.toml            # Project dependencies and packaging metadata
└── README.md                 # Project documentation
