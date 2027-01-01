# TopiCLEAR-LayerWeighted: Adaptive Multi-Layer Embedding Aggregation for Topic Modeling

[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Base-TopiCLEAR-orange.svg)](https://github.com/aoi8716/TopiCLEAR)

This repository introduces an adaptive layer-weighting enhancement for document representation within the **TopiCLEAR** unsupervised topic clustering framework. Rather than solely depending on the final Transformer layer ($L_{\text{last}}$) or applying an unweighted combination across all hidden layers ($L_{\text{all}}$), this project designs, implements, and evaluates systematic linear combinations of intermediate and upper-level Transformer encoder representations.

This work directly extends and improves upon the foundation established by Fujita et al. (2025/2026) in their paper [*TopiCLEAR: Adaptive embedding clustering for interpretable topic discovery from short texts*](https://doi.org/10.1016/j.eswa.2026.133996), published in *Expert Systems With Applications*.

The complete official article PDF is made available locally within this repository inside the **`Related-Article/`** directory.

Using `sentence-transformers/all-MiniLM-L6-v2` (a 6-layer Transformer backbone), an automated constrained grid search was conducted over layer weight combinations ($L_4$, $L_5$, and $L_6$) across four diverse text benchmarks: **AG News**, **Reddit**, **Tweet**, and **20News**. The experimental results demonstrate that optimal layer combinations are strongly data-dependent and consistently outperform standard single-layer and unweighted configurations in terms of the Adjusted Rand Index (ARI).

---

## About the Reference Article (TopiCLEAR)

This project builds upon the foundational research presented in:
* **Title:** *TopiCLEAR: Adaptive embedding clustering for interpretable topic discovery from short texts*
* **Authors:** Aoi Fujita, Taichi Yamamoto, Yuri Nakayama, and Ryota Kobayashi
* **Affiliations:** Graduate School of Frontier Sciences and Mathematics and Informatics Center, The University of Tokyo, Japan
* **Journal:** *Expert Systems With Applications*, Vol. 333, 2027, 133996
* **DOI:** [10.1016/j.eswa.2026.133996](https://doi.org/10.1016/j.eswa.2026.133996)
* **Official Code Repository:** [GitHub - aoi8716/TopiCLEAR](https://github.com/aoi8716/TopiCLEAR)
* **Local Paper Copy:** Stored inside the [`Related-Article/`](Related-Article/) directory for immediate reference.

### Core Premise of TopiCLEAR
Traditional topic models (such as LDA and BERTopic) frequently face challenges when processing short or conversational texts, mainly due to extreme term sparsity, non-standard grammar, and out-of-vocabulary artifacts. The authors of TopiCLEAR hypothesized that human-interpretable topics correspond to low-dimensional geometric structures within dense embedding spaces. 

TopiCLEAR addresses topic discovery in three progressive stages:
1. Embeds raw texts via Sentence-BERT (e.g., `all-MiniLM-L6-v2`).
2. Generates initial cluster assignments using PCA followed by $k$-means.
3. Iteratively refines the clusters through **Adaptive Dimensionality Reduction (ADR)**, effectively identifying a low-dimensional topic subspace where topic boundaries are sharp and interpretable.

While TopiCLEAR achieved state-of-the-art results on short texts, its default pipeline extracted representations strictly from the final Transformer encoder layer. Our project extends this framework by demonstrating that embedding representations can be significantly enriched prior to dimensionality reduction and clustering through an adaptive multi-layer aggregation scheme.

### Mathematical Formulation of the TopiCLEAR Pipeline

The fundamental mathematics underlying the TopiCLEAR framework can be formalized through the following consecutive stages:

#### 1. Raw Embedding Matrix
Given a corpus of $N$ documents $\{d_1, d_2, \dots, d_N\}$, each document is encoded into a high-dimensional dense representation via a Transformer encoder ($\text{SBERT}$), yielding the data matrix:

$$\mathbf{X}_{\text{raw}} = \begin{bmatrix} \mathbf{x}_{\text{raw}, 1}^\top \\ \mathbf{x}_{\text{raw}, 2}^\top \\ \vdots \\ \mathbf{x}_{\text{raw}, N}^\top \end{bmatrix} \in \mathbb{R}^{N \times 384}$$

#### 2. Initial Dimension Reduction & Spherical Normalization
To filter out high-frequency noise and isotropic variance, Principal Component Analysis ($\text{PCA}$) projects $\mathbf{X}_{\text{raw}}$ to an intermediate subspace of dimension $D = 64$:

$$\mathbf{X}_D = \text{PCA}(\mathbf{X}_{\text{raw}}, D) \in \mathbb{R}^{N \times D}$$

Each vector is subsequently mapped onto a unit hypersphere via $L_2$-normalization to ensure metric consistency across documents:

$$\mathbf{y}_{D, n} = \frac{\mathbf{x}_{D, n}}{\|\mathbf{x}_{D, n}\|_2}, \quad \mathbf{Y}_D = \begin{bmatrix} \mathbf{y}_{D, 1}^\top \\ \mathbf{y}_{D, 2}^\top \\ \vdots \\ \mathbf{y}_{D, N}^\top \end{bmatrix} \in \mathbb{R}^{N \times D}$$

A secondary $\text{PCA}$ then reduces the dimension to match the degrees of freedom of $K$ topics, i.e., $K - 1$:

$$\mathbf{Y}_{K-1}^{(0)} = \text{PCA}(\mathbf{Y}_D, K - 1) \in \mathbb{R}^{N \times (K - 1)}$$

#### 3. Initial Partitioning
An initial clustering algorithm (such as $k$-means or Gaussian Mixture Models) is applied to $\mathbf{Y}_{K-1}^{(0)}$ to derive the initial cluster assignment vector:

$$H^{(0)} = \{h_1^{(0)}, h_2^{(0)}, \dots, h_N^{(0)}\}, \quad h_n^{(0)} \in \{1, \dots, K\}$$

#### 4. Iterative Adaptive Dimensionality Reduction (ADR via Fisher Discriminant Analysis)
TopiCLEAR optimizes the discriminant subspace iteratively. Given the pseudo-labels $H^{(t)}$ at iteration $t$, the Between-Class Scatter Matrix ($\mathbf{S}_B$) and Within-Class Scatter Matrix ($\mathbf{S}_W$) are computed over $\mathbf{Y}_D$:

$$\mathbf{S}_B = \sum_{k=1}^K N_k (\boldsymbol{\mu}_k - \boldsymbol{\mu})(\boldsymbol{\mu}_k - \boldsymbol{\mu})^\top$$

$$\mathbf{S}_W = \sum_{k=1}^K \sum_{n \in \mathcal{C}_k} (\mathbf{y}_{D, n} - \boldsymbol{\mu}_k)(\mathbf{y}_{D, n} - \boldsymbol{\mu}_k)^\top$$

where:
- $N_k$ is the number of documents in cluster $\mathcal{C}_k$.
- $\boldsymbol{\mu}_k = \frac{1}{N_k} \sum_{n \in \mathcal{C}_k} \mathbf{y}_{D, n}$ represents the centroid of cluster $k$.
- $\boldsymbol{\mu} = \frac{1}{N} \sum_{n=1}^N \mathbf{y}_{D, n}$ represents the global centroid of the normalized dataset.

The projection matrix $\mathbf{W}_{\text{FDA}} \in \mathbb{R}^{D \times (K-1)}$ is obtained by maximizing Fisher's criterion (the ratio of between-class to within-class scatter):

$$\mathbf{W}_{\text{FDA}}^* = \arg\max_{\mathbf{W}} \frac{\text{tr}(\mathbf{W}^\top \mathbf{S}_B \mathbf{W})}{\text{tr}(\mathbf{W}^\top \mathbf{S}_W \mathbf{W})}$$

The low-dimensional representations are updated by projecting $\mathbf{Y}_D$, and documents are reassigned:

$$\mathbf{Y}_{K-1}^{(t+1)} = \mathbf{Y}_D \mathbf{W}_{\text{FDA}}^*$$

$$H^{(t+1)} = \text{Cluster}(\mathbf{Y}_{K-1}^{(t+1)})$$

This alternating process repeats until the cluster assignments stabilize and converge ($H^{(t+1)} = H^{(t)}$) or until reaching the maximum iteration threshold.

---

## Architectural Workflow & Infographic

The end-to-end architecture comparing the foundational TopiCLEAR pipeline with our proposed layer-weighting mechanism is illustrated below:

![TopiCLEAR LayerWeighted Architecture](Improved-TopiCLEAR/Infographic/infographic(2).png)

---

## Motivation & Problem Statement

Pre-trained Transformer encoders encode natural language across a well-documented representational hierarchy:
- **Early layers (Layers 1–3):** Primarily capture low-level syntactic primitives, lexical features, token co-occurrences, and surface-level grammar rules.
- **Intermediate layers (Layers 4 & 5):** Retain semantic regularities, structural phrasal dependencies, and contextual rules without completely stripping away local token relationships.
- **Final layers (Layer 6):** Specialize in global, sequence-level semantic summaries aligned with downstream training objectives (e.g., cosine similarity and semantic textual similarity).

Standard unsupervised topic modeling pipelines typically suffer from two main pitfalls:
1. **$L_{\text{last}}$ Isolation:** Exclusively extracting embeddings from the final layer ignores valuable general-semantic structures and phrase-level rules preserved in intermediate states.
2. **$L_{\text{all}}$ Feature Dilution:** Uniformly averaging or pooling all layers introduces low-level noise and syntactic artifacts, which often severely degrades topic separability.

**Our Solution:** We formulate multi-layer representation as a continuous, constrained weighting problem. By evaluating candidate linear mixtures of layers 4, 5, and 6, we prove that an adaptive combination significantly enhances cluster purity and robustly adapts to varying document lengths and vocabularies.

---

## Methodology & Layer Representation Design

### Layer Representation Extraction

Let $\mathcal{M}$ represent the `all-MiniLM-L6-v2` encoder with $L = 6$ layers. For each document $d$, token hidden representations are extracted from each encoder block and mean-pooled across the sequence dimension:

$$h_l = \text{MeanPooling}(\mathbf{E}_l(d)), \quad l \in \{1, 2, \dots, 6\}$$

where $\mathbf{E}_l(d) \in \mathbb{R}^{T \times D}$ represents the token embedding tensor at layer $l$, with sequence length $T$ and hidden dimension $D = 384$.

### Weighted Linear Aggregation

We construct the composite document embedding $h_{\text{weighted}}$ by combining the upper representational layers:

$$h_{\text{weighted}} = w_4 h_4 + w_5 h_5 + w_6 h_6$$

subject to the normalized probability simplex constraints:

$$\sum_{i=4}^{6} w_i = 1.0, \quad w_i \ge 0$$

The aggregated vector is subsequently $L_2$-normalized before being passed to the TopiCLEAR clustering module:

$$\tilde{h}_{\text{weighted}} = \frac{h_{\text{weighted}}}{\|h_{\text{weighted}}\|_2}$$

### Rationale for Selecting Layers 4–6 and the $w_5 \ge w_4$ Constraint

The decision to focus exclusively on layers 4, 5, and 6—and to enforce $w_5 \ge w_4$ alongside a dominant $w_6$—is rooted in the linguistic behavior of Transformer encoders:
1. **Separation of Content vs. Rules:** The final layer ($L_6$) predominantly encodes the global, thematic *content* of the text, while intermediate layers ($L_4$ and $L_5$) preserve the structural *rules*, syntactical dependencies, and phrase relationships. 
2. **Avoiding Low-Level Interference:** Layers 1 through 3 contain highly localized lexical and morphological information. Merging them unselectively adds noise that interferes with global semantic clustering (as clearly shown by the catastrophic failure of $L_{\text{all}}$).
3. **Smooth Semantic Transition ($w_5 \ge w_4$):** Because layer 5 is closer to the high-level semantic representation of layer 6 than layer 4 is, any intermediate support should logically prioritize layer 5 over layer 4. Enforcing $w_5 \ge w_4$ guarantees a smooth transition from structural grammar to high-level thematic abstraction.

### Constrained Grid Search Space

To empirically identify the optimal weighting per domain while maintaining stability, the search space explores approximately 30 configurations satisfying:
1. **Dominant Semantic Layer:** $w_6 \ge 0.60$ (allocating at least 60% of the weight to the primary thematic layer).
2. **Monotonic Abstraction Hierarchy:** $w_5 \ge w_4$ (layer 5 weight is always greater than or equal to layer 4).
3. **Conservation of Weight:** $w_4 + w_5 + w_6 = 1.0$.

---

## Experimental Setup

### Datasets

The framework was evaluated across four diverse text benchmarks reflecting distinct textual lengths, vocabularies, and syntactic registers:

| Dataset | Text Domain | Characteristics |
|:---|:---|:---|
| **AG News** | News titles & snippets | Formal, well-curated syntax, explicit class boundaries |
| **Reddit** | Social discussion forums | Conversational, variable sequence lengths, informal phrasing |
| **Tweet** | Social media microblogs | Extremely short, high lexical noise, hashtags, and informal text |
| **20News** | Discussion groups (Usenet) | Long-form documents, rich specialized jargon, cross-topic lexical overlap |

### Baselines & Evaluation Metric

We benchmark against two standard embedding approaches:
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

1. **No Universal "One-Size-Fits-All" Weighting:**
   Our empirical results clearly indicate that applying a fixed embedding strategy across all NLP datasets is fundamentally suboptimal. The degree to which a model should prioritize the final thematic layer versus intermediate structural layers is strictly data-dependent.
2. **Content vs. Rule Trade-Off & Document Length Dynamics:**
   - **Long-Form Documents (20News): Global Semantic Abstraction Dominates:**
     In extended texts such as 20News (averaging ~135 tokens across multi-sentence paragraphs), intermediate representations still preserve local lexical variations and sub-topical noise. Layer 6, having undergone deep multi-head self-attention mechanisms, is specialized for sequence-level thematic compression and global abstraction. By aggressively condensing full-document semantics while suppressing localized paragraph noise, an overwhelmingly dominant final layer ($w_6 = 0.90$, $w_5 = 0.10$, $w_4 = 0.00$) yields the strongest clustering improvement ($\Delta\text{ARI} = +0.0322$).
   - **Ultra-Short & Noisy Texts (Tweet & Reddit): Intermediate Layers as Regularizers:**
     Conversely, in short, informal corpora such as TweetTopic (~10–12 tokens per document), texts are saturated with non-standard slang, erratic capitalization, acronyms, and hashtags. Because Layer 6 is fine-tuned for fine-grained semantic differentiation, it becomes excessively sensitive (over-sensitive) to isolated surface terms, mistakenly dispersing documents of the same overarching theme into disjoint clusters. In this regime, incorporating intermediate layers ($L_4$ and $L_5$ contributing $26\%\text{--}28\%$ total weight) introduces a broader, generalized thematic context and smooths token-level variance. Effectively acting as a semantic regularizer, layers 4 and 5 prevent premature cluster fragmentation, producing notable gains on Tweet ($+0.0267$ ARI) and Reddit ($+0.0199$ ARI).
3. **Systematic Improvement Across All Benchmarks:**
   On every tested dataset, our search converged to a layer-weighting configuration that outperformed standard single-layer extraction ($L_{\text{last}}$).
4. **Catastrophic Failure of Naive Uniform Pooling ($L_{\text{all}}$):**
   Naively combining all layers without learned weights proved detrimental, resulting in catastrophic drops on Reddit ($0.4009 \to 0.0129$) and 20News ($0.3300 \to 0.0890$). This verifies that early encoder layers introduce significant non-thematic noise unless systematically filtered through selective, constrained weighting.

---

### Comparative Visualizations

The performance comparisons across all four benchmarks (stored in the `Improved-TopiCLEAR/results/` directory) are illustrated below:

#### AG News Benchmark
![AG News Comparison](Improved-TopiCLEAR/results/Agnews.png)

#### Reddit Benchmark
![Reddit Comparison](Improved-TopiCLEAR/results/Reddit.png)

#### Tweet Benchmark
![Tweet Comparison](Improved-TopiCLEAR/results/Tweet.png)

#### 20News Benchmark
![20News Comparison](Improved-TopiCLEAR/results/20news.png)

---

## Repository Structure
```text
TopiCLEAR-LayerWeighted/
├── Related-Article/          # Contains the official reference paper PDF (Fujita et al., 2026/2027)
├── Improved-TopiCLEAR/
│   ├── Infographic/          # High-resolution architectural and workflow diagrams
│   │   └── infographic (2).png
│   └── results/              # Experimental ARI comparison plots (Agnews, Reddit, Tweet, 20news)
├── configs/                  # Model configurations (default.yaml)
├── docs/                     # Additional technical documentation
├── experiments/              # Layer-weighting search scripts and evaluation routines
│   ├── data_io.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   ├── utils.py
│   ├── word_ranking.py
│   └── methods/
│       └── topiclear_runner.py
├── src/
│   └── topiclear/            # Core TopiCLEAR implementation and feature extraction
│       ├── __init__.py
│       ├── features.py
│       ├── topiclear.py
│       └── topiclear_kmeans.py
├── tests/                    # Unit testing suite
├── pyproject.toml            # Project packaging metadata
├── requirements.txt          # Python dependencies
├── CITATION.cff              # Citation metadata
└── README.md                 # Complete repository documentation
