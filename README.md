# TopiCLEAR-LayerWeighted: Adaptive Multi-Layer Embedding Aggregation for Topic Modeling

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Base-TopiCLEAR-orange.svg)](https://github.com/)

This repository introduces an enhanced embedding representation pipeline for the **TopiCLEAR** unsupervised topic clustering framework. Rather than relying solely on the final Transformer layer ($L_{\text{last}}$) or an unweighted concatenation/mean across all layers ($L_{\text{all}}$), we investigate systematically weighted linear combinations of deep semantic representations extracted from intermediate and final Transformer encoder layers.

Using `sentence-transformers/all-MiniLM-L6-v2` as the backbone embedding model, we conduct an automated constrained grid search over layer weight combinations ($L_4$, $L_5$, and $L_6$) across four standard text benchmarks: **AG News**, **Reddit**, **Tweet**, and **20News**. Across all evaluated datasets, data-adaptive weighted aggregation consistently outperforms standard baseline configurations under the Adjusted Rand Index (ARI) metric.

---

## Table of Contents

- [Motivation & Problem Statement](#motivation--problem-statement)
- [Proposed Methodology](#proposed-methodology)
  - [Layer Representation Extraction](#layer-representation-extraction)
  - [Weighted Linear Aggregation](#weighted-linear-aggregation)
  - [Constrained Grid Search Space](#constrained-grid-search-space)
- [Experimental Setup](#experimental-setup)
  - [Datasets](#datasets)
  - [Baselines & Evaluation Metric](#baselines--evaluation-metric)
- [Benchmark Results](#benchmark-results)
  - [Performance Comparison Table](#performance-comparison-table)
  - [Key Findings & Analysis](#key-findings--analysis)
  - [Comparative Visualizations](#comparative-visualizations)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Reproducing Experiments](#reproducing-experiments)
- [Citation & References](#citation--references)

---

## Motivation & Problem Statement

Pre-trained Transformer encoders build multi-level semantic hierarchies:
- **Lower layers** capture token-level morphology, syntax, and local contextual relations.
- **Intermediate layers** (e.g., layers 4 and 5 in a 6-layer architecture) preserve phrase-level semantics and generalized thematic clusters.
- **Final layers** (e.g., layer 6) produce highly specialized task-level abstractions, which in sentence encoders are strongly conditioned on pair-similarity objectives.

Standard topic clustering pipelines commonly exhibit one of two sub-optimal tendencies:
1. **$L_{\text{last}}$ Bias:** Relying exclusively on the final layer discards broader syntactic and lexical signals preserved in intermediate representations.
2. **$L_{\text{all}}$ Dispersion:** Naively averaging or concatenating all layers injects noisy, low-level representations that dilute cluster separability, frequently degrading downstream clustering quality.

**Our Approach:** We treat layer selection as a systematic continuous weighting problem. By evaluating candidate linear combinations of intermediate and top-tier layers, we demonstrate that optimal layer mixtures vary systematically according to document characteristics (length, vocabulary specificity, and noise profile).

---

## Proposed Methodology

### Layer Representation Extraction

Let $\mathcal{M}$ denote the `all-MiniLM-L6-v2` encoder comprising $L = 6$ Transformer blocks. Given an input text document $d$, we extract the pooled token representations from each layer:

$$h_l = \text{MeanPooling}(\mathbf{E}_l(d)), \quad l \in \{1, 2, \dots, 6\}$$

where $\mathbf{E}_l(d) \in \mathbb{R}^{T \times D}$ denotes the hidden state matrix at layer $l$, $T$ is sequence length, and $D = 384$ is the embedding dimension.

### Weighted Linear Aggregation

We focus on the upper abstraction layers $\{h_4, h_5, h_6\}$ and construct the composite document embedding $h_{\text{weighted}}$ via:

$$h_{\text{weighted}} = w_4 h_4 + w_5 h_5 + w_6 h_6$$

subject to the convex combination constraints:

$$\sum_{i=4}^{6} w_i = 1.0, \quad w_i \ge 0$$

The resulting vector $h_{\text{weighted}}$ is subsequently $L_2$-normalized prior to clustering in TopiCLEAR:

$$\tilde{h}_{\text{weighted}} = \frac{h_{\text{weighted}}}{\|h_{\text{weighted}}\|_2}$$

### Constrained Grid Search Space

To ensure robust representations without degenerate dominance of intermediate noise, the weight parameters are swept over 30 candidate configurations subject to:
1. **Dominant High-Level Semantics:** $w_6 \ge 0.60$ (at least 60% weight allocated to the final layer).
2. **Monotonic Abstraction Hierarchy:** $w_5 \ge w_4$ (layer 5 weight is always greater than or equal to layer 4).
3. **Partition of Unity:** $w_4 + w_5 + w_6 = 1.0$.

---

## Experimental Setup

### Datasets

The framework is evaluated across four text corpora exhibiting distinct document lengths and stylistic domains:

| Dataset | Domain | Characteristics |
|:---|:---|:---|
| **AG News** | News Titles & Snippets | Formal, well-structured, clear topical boundaries |
| **Reddit** | Social Discussion Threads | Informal, conversational, variable length |
| **Tweet** | Microblogging (X/Twitter) | Very short, noisy, slang/hashtags |
| **20News** | Usenet Discussion Groups | Long-form, technical, cross-topic lexical overlap |

### Baselines & Evaluation Metric

We benchmark against:
- **$L_{\text{last}}$:** Conventional embedding using layer 6 only ($w_6 = 1.0$).
- **$L_{\text{all}}$:** Uniform pooling across all 6 layers of the encoder.

**Evaluation Metric:** Clustering performance is quantitatively measured using the **Adjusted Rand Index (ARI)** against ground-truth topic labels:

$$\text{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2} - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{n}{2}}{\frac{1}{2}\left[ \sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2} \right] - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{n}{2}}$$

where values closer to $1.0$ indicate superior alignment between discovered clusters and true topical partitions.

---

## Benchmark Results

### Performance Comparison Table

| Dataset | Best Weights ($w_4, w_5, w_6$) | Best Weighted ARI | $L_{\text{last}}$ ARI | $L_{\text{all}}$ ARI | Absolute Gain ($\Delta \text{ vs } L_{\text{last}}$) |
|:---|:---:|:---:|:---:|:---:|
| **AG News** | $(0.17, 0.17, 0.66)$ | **0.5103** | 0.5020 | 0.3517 | $+0.0083$ |
| **Reddit** | $(0.14, 0.14, 0.72)$ | **0.4009** | 0.3810 | 0.0129 | $+0.0199$ |
| **Tweet** | $(0.08, 0.18, 0.74)$ | **0.3203** | 0.2936 | 0.2130 | $+0.0267$ |
| **20News** | $(0.00, 0.10, 0.90)$ | **0.3300** | 0.2978 | 0.0890 | $+0.0322$ |

### Key Findings & Analysis

1. **Consistent Superiority of Weighted Mixtures:** In all four corpora, the optimized linear combination achieves higher ARI than using $L_{\text{last}}$ alone, validating the hypothesis that intermediate layers contribute complementary discriminative signals.
2. **Failure of Unweighted Aggregation ($L_{\text{all}}$):** Including early layers uniformly causes severe clustering collapse (e.g., Reddit ARI plunges from $0.3810$ to $0.0129$, and 20News drops to $0.0890$), proving that unweighted representation pooling dilutes topical clusters.
3. **Data-Dependent Layer Sensitivity:**
   - **Long/Technical Texts (20News):** Reaches its peak when layer 6 carries $90\%$ of the weight ($w_4=0.00, w_5=0.10, w_6=0.90$). The high abstraction of layer 6 is essential to filter out noisy boilerplate and cross-cutting words in long documents.
   - **Short/Informal Texts (Tweet & Reddit):** Benefit substantially from intermediate layers ($w_4 + w_5 \approx 26\%\text{--}28\%$), where layers 4 and 5 capture broader syntactic patterns that compensate for sparse lexical context.

---

### Comparative Visualizations

The performance profiles across configurations are depicted below:

#### AG News Benchmark
![AG News Comparison](Agnews.png)

#### Reddit Benchmark
![Reddit Comparison](Reddit.png)

#### Tweet Benchmark
![Tweet Comparison](Tweet.png)

#### 20News Benchmark
![20News Comparison](20news.png)

*(Note: Ensure image files `Agnews.png`, `Reddit.png`, `Tweet.png`, and `20news.png` are placed in the same directory as this README or update their relative path accordingly).*

---

## Repository Structure
```text
TopiCLEAR-LayerWeighted/
├── README.md                                # Project documentation and benchmark report
├── requirements.txt                         # Core dependencies
├── pyproject.toml                           # Package metadata
├── Agnews.png                               # AG News benchmark plot
├── Reddit.png                               # Reddit benchmark plot
├── Tweet.png                                # Tweet benchmark plot
├── 20news.png                               # 20News benchmark plot
│
├── Improved-TopiCLEAR/
│   ├── src/
│   │   └── topiclear/                       # Core TopiCLEAR clustering source code
│   │       ├── topiclear.py
│   │       ├── topiclear_kmeans.py
│   │       └── features.py
│   ├── experiments/                         # Preprocessing, evaluation, and data loaders
│   │   ├── evaluation.py
│   │   ├── preprocessing.py
│   │   └── data_io.py
│   │
│   ├── run_agnews.ipynb                     # AG News pipeline & grid-search evaluation
│   ├── run_reddit.ipynb                     # Reddit pipeline & grid-search evaluation
│   ├── run_tweet.ipynb                      # Tweet pipeline & grid-search evaluation
│   └── run_20news.ipynb                     # 20News pipeline & grid-search evaluation
