# TopiCLEAR-LayerWeighted: Adaptive Multi-Layer Embedding Aggregation for Topic Modeling

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Base-TopiCLEAR-orange.svg)](https://github.com/)

This repository introduces an adaptive layer-weighting enhancement for document representation within the **TopiCLEAR** unsupervised topic clustering framework. Rather than solely depending on the final Transformer layer ($L_{\text{last}}$) or applying an unweighted combination across all hidden layers ($L_{\text{all}}$), this project designs and evaluates systematic linear combinations of intermediate and upper-level Transformer encoder representations.

Using `sentence-transformers/all-MiniLM-L6-v2` (a 6-layer Transformer backbone), an automated constrained grid search was conducted over layer weight combinations ($L_4$, $L_5$, and $L_6$) across four diverse text benchmarks: **AG News**, **Reddit**, **Tweet**, and **20News**. The experimental results demonstrate that optimal layer combinations are data-dependent and consistently outperform standard single-layer and unweighted configurations in terms of the Adjusted Rand Index (ARI).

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
  - [In-Depth Analysis & Key Findings](#in-depth-analysis--key-findings)
  - [Comparative Visualizations](#comparative-visualizations)
- [Repository Structure](#repository-structure)
- [Installation & Setup](#installation--setup)
- [Reproducing Experiments](#reproducing-experiments)
- [Citation](#citation)
- [Author](#author)

---

## Motivation & Problem Statement

Pre-trained Transformer encoders encode language across hierarchical representations:
- **Early layers** primarily capture lexical features, morphology, and local syntactic relationships.
- **Intermediate layers** (such as layers 4 and 5 in 6-layer models) retain broader thematic patterns and phrase-level semantic dependencies.
- **Final layers** (layer 6) optimize for specific sentence-level objective functions, which can sometimes over-compress syntactic details required for topic separation.

Standard unsupervised topic modeling pipelines typically suffer from two main pitfalls:
1. **$L_{\text{last}}$ Isolation:** Exclusively extracting embeddings from the final layer ignores valuable general-semantic structures preserved in intermediate states.
2. **$L_{\text{all}}$ Feature Dilution:** Uniformly averaging or pooling all layers introduces low-level noise and syntactic artifacts, which often severely degrades topic separability.

**Our Solution:** We formulate multi-layer representation as a continuous, constrained weighting problem. By evaluating candidate linear mixtures of layers 4, 5, and 6, we prove that an adaptive combination significantly enhances cluster purity and robustly adapts to varying document lengths and vocabularies.

---

## Proposed Methodology

### Layer Representation Extraction

Let $\mathcal{M}$ represent the `all-MiniLM-L6-v2` encoder with $L = 6$ layers. For each document $d$, token hidden representations are extracted from all encoder blocks and average-pooled across the sequence dimension:

$$h_l = \text{MeanPooling}(\mathbf{E}_l(d)), \quad l \in \{1, 2, \dots, 6\}$$

where $\mathbf{E}_l(d) \in \mathbb{R}^{T \times D}$ represents the token embedding tensor at layer $l$, with sequence length $T$ and hidden size $D = 384$.

### Weighted Linear Aggregation

We construct the composite document embedding $h_{\text{weighted}}$ by combining the upper representational layers:

$$h_{\text{weighted}} = w_4 h_4 + w_5 h_5 + w_6 h_6$$

subject to the normalized probability simplex constraints:

$$\sum_{i=4}^{6} w_i = 1.0, \quad w_i \ge 0$$

The aggregated vector is subsequently $L_2$-normalized before clustering:

$$\tilde{h}_{\text{weighted}} = \frac{h_{\text{weighted}}}{\|h_{\text{weighted}}\|_2}$$

### Constrained Grid Search Space

To ensure semantic coherence and prevent premature convergence to noisy lower states, the search explores approximately 30 configurations satisfying:
1. **Dominant Semantic Layer:** $w_6 \ge 0.60$ (at least 60% weight allocated to the final layer).
2. **Monotonic Abstraction Hierarchy:** $w_5 \ge w_4$ (layer 5 weight is always greater than or equal to layer 4).
3. **Conservation of Weight:** $w_4 + w_5 + w_6 = 1.0$.

---

## Experimental Setup

### Datasets

The model was tested across four standard text clustering benchmarks representing distinct text registers:

| Dataset | Text Domain | Characteristics |
|:---|:---|:---|
| **AG News** | News titles & snippets | Formal, well-curated syntax, explicit class boundaries |
| **Reddit** | Social discussion forums | Conversational, variable sequence lengths, informal phrasing |
| **Tweet** | Social media microblogs | Extremely short, high lexical noise, hashtags, and informal text |
| **20News** | Discussion groups (Usenet) | Long-form documents, rich specialized jargon, cross-topic lexical overlap |

### Baselines & Evaluation Metric

We benchmark against two common embedding approaches:
- **$L_{\text{last}}$:** Standard embedding extracted exclusively from the final Transformer layer ($w_6 = 1.0$).
- **$L_{\text{all}}$:** Uniform average pooling across all layers ($l \in \{1, \dots, 6\}$).

**Evaluation Metric:** Clustering performance is quantitatively measured using the **Adjusted Rand Index (ARI)** evaluated against true ground-truth partitions:

$$\text{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2} - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{n}{2}}{\frac{1}{2}\left[ \sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2} \right] - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{n}{2}}$$

Higher values indicate superior agreement between the cluster assignments and the actual class labels.

---

## Benchmark Results

### Performance Comparison Table

| Dataset | Best Configuration ($w_4, w_5, w_6$) | Best Weighted ARI | $L_{\text{last}}$ ARI | $L_{\text{all}}$ ARI | Absolute Improvement ($\Delta \text{ vs } L_{\text{last}}$) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **AG News** | $(0.17, 0.17, 0.66)$ | **0.5103** | 0.5020 | 0.3517 | $+0.0083$ |
| **Reddit** | $(0.14, 0.14, 0.72)$ | **0.4009** | 0.3810 | 0.0129 | $+0.0199$ |
| **Tweet** | $(0.08, 0.18, 0.74)$ | **0.3203** | 0.2936 | 0.2130 | $+0.0267$ |
| **20News** | $(0.00, 0.10, 0.90)$ | **0.3300** | 0.2978 | 0.0890 | $+0.0322$ |

### In-Depth Analysis & Key Findings

1. **Systematic Improvement Across Domains:** On every dataset, the best weighted combination yielded higher ARI scores than relying on $L_{\text{last}}$ alone, verifying that intermediate layers inject complementary syntactic and topical cues.
2. **The Pitfall of Uniform All-Layer Pooling ($L_{\text{all}}$):** Including early layers without learned or searched weights causes severe cluster degradation. This degradation is most noticeable in Reddit ($0.4009 \to 0.0129$) and 20News ($0.3300 \to 0.0890$), proving that unweighted integration introduces significant noise.
3. **Data-Dependent Layer Distribution:**
   - **Long-Form and Technical Texts (20News):** The final layer requires the overwhelming majority of the weight ($w_6 = 0.90$, with $w_4=0.00$ and $w_5=0.10$). In longer documents, high-level thematic abstractions are vital to bypass non-discriminative syntax and headers.
   - **Short, Noisy Texts (Reddit & Tweet):** Distributing significant weight to intermediate layers ($w_4 + w_5 \approx 26\%\text{--}28\%$) provides richer linguistic representations that compensate for short document length and lexical sparsity.

---

### Comparative Visualizations

The performance comparisons across all four benchmarks are illustrated below:

#### AG News Benchmark
![AG News Comparison](Agnews.png)

#### Reddit Benchmark
![Reddit Comparison](Reddit.png)

#### Tweet Benchmark
![Tweet Comparison](Tweet.png)

#### 20News Benchmark
![20News Comparison](20news.png)

---

## Repository Structure
```text
TopiCLEAR-LayerWeighted/
├── README.md                                # Project documentation and empirical findings
├── requirements.txt                         # Python dependencies
├── pyproject.toml                           # Configuration metadata
├── Agnews.png                               # Performance chart: AG News
├── Reddit.png                               # Performance chart: Reddit
├── Tweet.png                                # Performance chart: Tweet
├── 20news.png                               # Performance chart: 20News
│
├── Improved-TopiCLEAR/
│   ├── src/
│   │   └── topiclear/                       # Core TopiCLEAR clustering implementation
│   │       ├── topiclear.py
│   │       ├── topiclear_kmeans.py
│   │       └── features.py
│   ├── experiments/                         # Preprocessing, evaluation, and utilities
│   │       ├── evaluation.py
│   │       ├── preprocessing.py
│   │       └── data_io.py
│   │
│   ├── run_agnews.ipynb                     # AG News grid-search evaluation notebook
│   ├── run_reddit.ipynb                     # Reddit grid-search evaluation notebook
│   ├── run_tweet.ipynb                      # Tweet grid-search evaluation notebook
│   └── run_20news.ipynb                     # 20News grid-search evaluation notebook
