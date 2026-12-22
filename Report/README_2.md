<<<<<<< HEAD
# Decoding-COVID-19-Severity-Using-Single-Cell-Transcriptomics

### From Raw Data to Predictive Modeling

This project presents a complete analysis of single-cell RNA sequencing (scRNA-seq) data from COVID-19 patients.

The goal of this work was not only to analyze the biological differences between disease severities, but also to carefully build and evaluate machine learning models — while avoiding common mistakes like data leakage.

The project combines:

* 🔬 Single-cell preprocessing and quality control
* 🧬 Cell type annotation and biological interpretation
* 📊 Differential expression analysis
* 🤖 Supervised machine learning models
* ⚠️ Careful validation design to prevent misleading results

📄 The full detailed report is included in this repository:
See `Report.pdf` 

---

# 📌 Project Objective

The main objective of this project was:

> To determine whether gene expression patterns in immune cells (PBMCs) can predict COVID-19 severity.

We wanted to answer:

* Do different severities (Mild, Severe, Critical) show distinct transcriptomic signatures?
* Are these signatures consistent across immune cell types?
* Can machine learning models generalize to unseen severity groups?
* How much can data leakage inflate model performance?

---

# 📂 Dataset Description

**Dataset:** GSE293707
**Source:** NCBI Gene Expression Omnibus (GEO)

This dataset contains single-cell RNA-seq data from:

* Healthy controls
* Mild COVID-19
* Severe COVID-19
* Critical COVID-19

### Dataset Statistics

* 72,809 cells (before filtering)
* 36,602 genes
* 4 pooled samples (GSM IDs):

  * GSM8888963 → Healthy
  * GSM8888964 → Mild
  * GSM8888965 → Severe
  * GSM8888966 → Critical

### Important Limitation ⚠️

Each severity group contains **only one biological sample** (pooled donors).

This means:

* We do not have true biological replicates.
* Statistical testing is limited.
* There is risk of donor-specific bias.
* Careful model validation is extremely important.

---

# 🔬 Phase 1 — Single-Cell RNA-seq Analysis Pipeline

This phase focused on cleaning, organizing, and understanding the biological structure of the dataset.

---

## 1️⃣ Quality Control (QC)

For each cell, we calculated:

* Number of detected genes (`n_genes`)
* Total UMI counts (`n_counts`)
* Percentage of mitochondrial genes (`mito_percent`)

Cells were filtered using:

* 300 < n_genes < 4000
* 800 < n_counts < 30000
* mito_percent < 15%

After filtering:

* 63,736 high-quality cells remained
* 25,057 genes remained

This step removed low-quality cells and potential doublets.

---

## 2️⃣ Normalization & Feature Selection

To remove technical bias caused by sequencing depth:

* Data was normalized (target_sum = 1e4)
* Log-transformed
* Scaled to zero mean and unit variance

Highly Variable Genes (HVGs) were selected using the Seurat v3 method.

* Top 3,000 HVGs used for downstream analysis

This ensures that downstream models focus on biological variation rather than technical noise.

---

## 3️⃣ Dimensionality Reduction

Principal Component Analysis (PCA) was applied.

* First 20 principal components selected
* Captured most biological variation
* Reduced noise and dimensionality

PCA plots showed:

* Gradual shifts between severity groups
* No perfect separation (which is expected in real biological data)

---

## 4️⃣ Clustering

Leiden clustering was performed at multiple resolutions.

Resolution 0.4 was selected because:

* Clusters were biologically meaningful
* Cell populations were not over-fragmented
* Cluster sizes remained large enough for modeling

---

## 5️⃣ Cell Type Annotation

Clusters were annotated using canonical marker genes.

Identified major immune populations:

* CD14+ Monocytes
* FCGR3A+ Monocytes
* CD4+ T cells
* CD8+ T cells
* NK cells
* B cells
* Plasma cells
* Dendritic cells
* Megakaryocytes

---

## 6️⃣ Differential Expression Analysis

Differential expression was used to identify genes associated with each severity group.

However:

Because each condition has only one sample,
formal statistical inference is not reliable.

Therefore:

* DEGs were used as **feature selection for ML**
* Not as definitive biological conclusions

---

# 🤖 Phase 2 — Machine Learning Modeling

The second phase focused on predicting disease severity.

---

# 🚨 A Critical Lesson: Data Leakage

Two modeling strategies were tested.

---

## ❌ Approach 1 — Leakage-Affected

In the first attempt:

* Differentially expressed genes were selected using the full dataset.
* Both training and test cells influenced feature selection.

Result:

* All models achieved AUC > 0.95
* Nearly identical performance across models
* Unrealistically high and suspicious results

Problem:

This is classic **data leakage**.

The model indirectly “saw” the test data during feature selection.

These results are not trustworthy.

---

## ✅ Approach 2 — Corrected Strategy

To fix this:

* Strict train/test separation enforced
* Leave-One-Severity-Out (LOSO) cross-validation used
* Healthy cells split into two disjoint subsets
* All models trained on identical splits
* Neural network included internal validation

This significantly improved methodological rigor.

Performance dropped slightly — which is expected — but remained strong.

---

# 🧠 Models Evaluated

1. Linear Discriminant Analysis (LDA)
2. Logistic Regression
3. Linear SVM
4. Advanced Neural Network (ResMLP-based MLP)

---

# 📊 Results Summary

## Cell-Type Level Results

* Monocytes, NK cells, and T cells showed very strong signals (AUC ≈ 0.98–0.99)
* Cycling cells benefited more from neural networks
* Linear models performed nearly as well as deep learning

This suggests:

The disease signal is largely linearly separable.

---

## Severity-Level Generalization

Using LOSO validation:

* Models generalized well to unseen severities
* Mild, Severe, and Critical all showed stable performance
* Indicates conserved disease-associated transcriptional signatures

---

# 🏆 Final Model Ranking

1️⃣ Advanced Neural Network (highest overall AUC)
2️⃣ Logistic Regression (best balance of performance + interpretability)
3️⃣ Linear SVM
4️⃣ LDA

---

# 🎯 Practical Conclusion

Although the neural network had the highest AUC:

Logistic Regression is the most practical model because:

* Nearly identical performance
* Much easier to interpret
* Computationally efficient
* Transparent gene weight interpretation

This aligns with published benchmarking studies (PMID: 35281805).

---

# 🧬 Biological Insights

* COVID-19 induces strong immune-related transcriptomic shifts.
* Myeloid cells (Monocytes, DCs) carry strong disease signals.
* NK cells also show robust signatures.
* The disease signature is conserved across severities.

This suggests potential for generalized immune-based diagnostic models.

---

# ⚠️ Limitations

* Only one biological sample per condition
* Potential residual feature-level leakage
* Healthy sample split across train/test
* No external validation dataset

Results should be interpreted cautiously.

---

# 🚀 Future Improvements

* Add more biological replicates
* Use pseudo-bulk modeling
* External validation cohort
* ElasticNet regularization
* More robust feature selection inside cross-validation folds

---

# 🛠️ Tools & Libraries

* Python
* Scanpy
* scikit-learn
* PyTorch
* NumPy
* Matplotlib

---
=======
# Single-Cell RNA-seq Analysis of COVID-19 PBMCs 

This repository contains the first part of an end-to-end single-cell RNA sequencing (scRNA-seq) pipeline applied to PBMC samples from COVID-19 patients.

The dataset includes four clinical groups:

- Healthy
- Mild
- Severe
- Critical

---

# 📊 Dataset Overview

**Dataset:** GSE293707 (NCBI GEO)  
**Tissue:** PBMC (Peripheral Blood Mononuclear Cells)  
**Raw size:** 72,809 cells × 36,602 genes  
**Samples (pooled):**

- GSM8888963 → Healthy
- GSM8888964 → Mild
- GSM8888965 → Severe
- GSM8888966 → Critical

Important note:  
Each severity corresponds to only **one pooled sample**, which limits biological replication and requires careful interpretation in downstream steps.

---

# Phase 1 — Quality Control (QC) and Filtering

The first step was to assess and remove low-quality cells.

For each cell, we computed:

- `n_genes`: number of detected genes  
- `n_counts`: total UMI counts  
- `mito_percent`: percent of mitochondrial gene expression  

Mitochondrial reads are commonly used as a quality indicator because dying or stressed cells tend to show abnormally high mitochondrial expression.

---

## Figure 1 — Relationship between n_counts and n_genes (colored by mito%)

![QC Scatter](Figures/output-2.png)

### Interpretation

This scatter plot helps visualize the structure of the dataset and the QC thresholds:

- Most cells follow the expected curve: higher `n_counts` → higher `n_genes`
- A small cluster appears at low gene counts and low UMI counts
- These low-quality cells show higher mitochondrial percentage (bright colors)

This is a typical sign of stressed or dying cells, which should be removed.

---

## Filtering thresholds

Based on the QC patterns, the following filters were applied:

- 300 < `n_genes` < 4000  
- 800 < `n_counts` < 30,000  
- `mito_percent` < 15%

After filtering:

- 63,736 cells remained  
- Genes detected in fewer than 3 cells were removed  
- Final matrix: 63,736 cells × 25,057 genes  

This filtering step is important because low-quality cells can distort downstream PCA and create artificial clusters.

---

# Phase 2 — Normalization and Feature Selection

After QC filtering, normalization was applied to remove technical effects such as sequencing depth.

Steps included:

1. Total-count normalization (`target_sum = 1e4`)
2. Log transformation
3. Scaling (mean = 0, variance = 1)

---

## Highly Variable Genes (HVGs)

Highly Variable Genes (HVGs) were selected using the **Seurat v3 method**, with:

- batch key = `gsm_id`
- top HVGs = 3,000 genes

This is an important detail because it ensures the selected HVGs represent biological variation rather than sample-specific technical artifacts.

---

# Phase 3 — PCA (Dimensionality Reduction)

Principal Component Analysis (PCA) was applied using the top 3,000 HVGs.

The goal of PCA is to reduce the dataset from thousands of genes into a smaller number of components that capture most of the variation.

---

## Figure 2 — PCA Variance Ratio (log-scale)

![Variance Ratio Log](Figures/output-3.png)

### Interpretation

This plot shows:

- A sharp drop in variance explained after the first few PCs
- PC1 captures the largest amount of variation
- The curve begins flattening after ~15 PCs

This suggests most meaningful structure is captured early.

---

## Figure 3 — PCA Variance Ratio (linear-scale)

![Variance Ratio Linear](Figures/output-4.png)

### Interpretation

This plot confirms the same idea more clearly:

- The first ~10 PCs explain most of the signal
- After ~15–20 PCs, additional PCs contribute only small gains

Based on both plots, **20 PCs** were selected for downstream analysis.

---

# Phase 4 — PCA Visualization and Global Data Structure

After PCA, we visualized the data in 2D using PC1 and PC2 to understand global structure and how severity groups relate to each other.

---

## Figure 4 — PCA colored by clinical severity

![PCA Severity](Figures/output-5.png)

### Interpretation

Several important observations can be made:

- The PBMC dataset shows the typical "L-shaped" structure in PCA space
- Severity groups strongly overlap, meaning there is no trivial separation
- However, a gradual shift can be observed from Healthy to more severe groups

This suggests that severity effects exist, but are subtle and mixed with cell-type-driven variation.

---

## Figure 5 — PCA colored by GSM sample ID

![PCA GSM](Figures/output-6.png)

### Interpretation

This plot highlights a key experimental limitation:

- Each severity corresponds to exactly one pooled sample
- Some structure may reflect sample-specific or donor-specific variation

This is important because it means later machine learning models may accidentally learn sample identity rather than disease biology if validation is not designed carefully.

---

## Figure 6 — PCA colored by binary condition (Healthy vs Disease)

![PCA Binary](Figures/output-7.png)

### Interpretation

- Healthy and Disease cells overlap heavily
- This confirms that disease signal is not cleanly separable in an unsupervised embedding
- More detailed downstream analysis (clustering, cell-type annotation, supervised learning) is required to detect severity-related transcriptional patterns

---

By the end of Phase 4:

- Low-quality cells were removed using QC filtering
- Data was normalized and scaled
- HVGs were selected in a batch-aware manner
- PCA captured the main structure of PBMC variation
- Severity effects were visible only as subtle shifts, not as clean clusters

This sets the foundation for the next stage of the pipeline: clustering and cell-type identification.







---

# Phase 5 — Clustering and Cluster-Level Exploration

After PCA, the next step was to group cells into biologically meaningful clusters.

To do this, we constructed a k-nearest-neighbor graph in PCA space and applied **Leiden clustering**.

Leiden clustering is commonly used in scRNA-seq because it:

- Works well on large graphs
- Detects communities (cell populations)
- Produces stable clusters compared to older algorithms

---

## 5.1 Testing different Leiden resolutions

Leiden clustering depends strongly on the **resolution parameter**.

- Low resolution → fewer clusters (broad populations)
- High resolution → more clusters (finer subtypes)

---

## Figure 7 — Leiden clustering across multiple resolutions

![Leiden Resolutions](Figures/output-8.png)

### Interpretation

This figure shows clustering results for:

- Resolution 0.1
- Resolution 0.2
- Resolution 0.4
- Resolution 0.6
- Resolution 0.8

Key observations:

- At **0.1**, only a few large clusters exist (too coarse).
- At **0.8**, many clusters appear (likely over-splitting).
- **0.4** provides a good balance:
  - major PBMC populations are separated
  - clusters remain large enough for downstream analysis
  - biological structure stays clean and interpretable

Based on this comparison, **resolution = 0.4** was selected as the final clustering resolution.

---

## 5.2 Final clustering (resolution = 0.4)

---

## Figure 8 — Final Leiden clustering (res = 0.4)

![Final Leiden](Figures/output-10.png)

### Interpretation

This plot shows the final Leiden clustering result:

- 18 clusters were detected (0–17)
- The clusters form clear groups in embedding space
- Several clusters are large (major immune populations)
- Several clusters are small (rare populations)

This cluster structure forms the foundation for:

- cell-type annotation
- cluster composition analysis
- downstream machine learning (cell-type specific modeling)

---

## 5.3 Cluster composition by condition (Healthy vs Disease)

To understand whether disease changes immune composition, we calculated for each cluster:

- fraction of cells coming from Disease
- fraction of cells coming from Healthy

---

## Figure 9 — Cluster composition by condition

![Cluster Composition](Figures/output-9.png)

### Interpretation

This stacked bar plot shows:

- Each bar is one Leiden cluster
- Blue = Disease
- Orange = Healthy

Important patterns:

- Some clusters are almost entirely Disease (blue-dominant)
- Some clusters are enriched for Healthy cells
- Many clusters contain a mixture

This suggests that COVID-19 affects immune composition, but not uniformly across all cell populations.

It also supports the idea that severity-related transcriptional changes may be **cell-type specific**, not global.

---

# Phase 6 — Marker Genes and Cell-Type Annotation

After clustering, we performed cluster annotation using marker genes.

This is one of the most important steps in scRNA-seq analysis, because:

- clusters alone are not meaningful without biological labels
- marker genes allow us to identify known immune cell types

Marker gene analysis was performed in two complementary ways:

1. **Ranked marker genes per cluster**  
2. **Dot plot of canonical immune markers across clusters**

---

## 6.1 Ranked marker genes per cluster

For each cluster, we identified genes that are highly expressed compared to the rest of the dataset.

---

## Figure 10 — Top marker genes for each cluster (cluster vs rest)

![Marker Ranking](Figures/output-11.png)

### Interpretation

Each panel shows:

- one cluster compared against all other cells
- top genes ranked by differential expression score

This figure provides the first biological clues for annotation.

Examples of recognizable marker patterns:

- **Monocyte markers:** LST1, S100A8, S100A9, FCN1, LGALS3  
- **T cell markers:** TRAC, IL7R, LTB  
- **Cytotoxic/NK markers:** NKG7, GNLY, GZMB  
- **B cell markers:** MS4A1, CD79A  
- **Plasma markers:** MZB1, JCHAIN  
- **Megakaryocyte markers:** PPBP  

This ranking is especially useful for identifying rare clusters.

---

## 6.2 Dot plot of canonical marker genes across clusters

To confirm cluster identity more clearly, we used a dot plot.

Dot plots summarize two key properties:

- **Dot size:** fraction of cells expressing the gene  
- **Dot color:** average expression level  

---

## Figure 11 — Dot plot of marker genes across clusters

![Marker Dotplot](Figures/output-12.png)

### Interpretation

This figure makes annotation more robust, because:

- it confirms marker expression patterns across all clusters
- it allows detection of mixed clusters
- it helps validate whether clusters correspond to known PBMC populations

For example:

- clusters with high TRAC/IL7R are likely CD4+ T cells  
- clusters with high NKG7/GNLY are NK or cytotoxic T cells  
- clusters with high MS4A1/CD79A are B cells  
- clusters with high LST1/S100A8/LYZ are monocytes  

---

## 6.3 Cluster similarity using heatmap

To check whether clusters are transcriptionally similar, we generated a heatmap based on gene expression.

---

## Figure 12 — Cluster heatmap (global expression patterns)

![Cluster Heatmap](Figures/output-13.png)

### Interpretation

This heatmap shows:

- rows: genes
- columns: clusters (ordered by hierarchical clustering)
- similar clusters appear closer together

This confirms:

- clusters form groups (for example, lymphoid vs myeloid)
- small clusters often attach to larger immune families
- the clustering is biologically coherent

---

## 6.4 Cluster similarity using a second marker visualization

We also generated an additional marker-based cluster overview.

---

## Figure 13 — Marker expression overview (violin/dot-style across clusters)

![Marker Overview](Figures/output-14.png)

### Interpretation

This visualization reinforces:

- which clusters share immune marker signatures
- which clusters represent rare populations
- which clusters are likely subtypes rather than major populations

It also serves as a second confirmation step before assigning final cell-type labels.

---

By the end of Phase 6:

- Leiden clustering was applied and optimized across resolutions
- Resolution 0.4 was selected as the best trade-off
- 18 clusters were detected
- Cluster composition was analyzed (Healthy vs Disease)
- Marker genes were computed per cluster
- Canonical markers were visualized using dot plots and heatmaps
- Clusters were prepared for final cell-type labeling

These steps provide the biological foundation needed for the next phases:
- cell-type level differential expression
- machine learning modeling per cell type
- severity prediction and generalization testing

>>>>>>> 6b460aa300e32b19af38af5988d555e1d1ea1548
