# Single-Cell RNA-seq Analysis of COVID-19 PBMCs: From Preprocessing to Predictive Modeling

**Mahla Entezari** · Bioinformatics course project (group work)

[Dataset: GSE293707](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293707) · [Analysis notebook](bioinformatics-project.ipynb)

## Overview

This project presents an end-to-end analysis of single-cell RNA sequencing (scRNA-seq) data derived from peripheral blood mononuclear cells (PBMCs) of healthy individuals and patients with varying severities of COVID-19. The primary objective was to establish a complete analytical pipeline, from quality control and cell-type annotation to the development and evaluation of predictive machine learning models, with an emphasis on biological interpretation and methodological limitations.

The analysis consists of two main stages:

- **Single-cell analysis:** quality control, highly variable gene selection, normalization, dimensionality reduction, clustering, marker-based cell-type annotation and exploratory differential expression analysis.
- **Predictive modeling:** cell-type-specific classification of individual cells as Healthy or Disease, with evaluation across held-out disease severity groups.

The predictive task is binary classification, rather than direct prediction of the four clinical severity classes. The dataset contains only one pooled sample per clinical category, which limits biological replication and requires careful interpretation of the results.

## Contents

- [1. Dataset and metadata](#1-dataset-and-metadata)
- [2. Quality control and filtering](#2-quality-control-and-filtering)
- [3. Normalization and feature selection](#3-normalization-and-feature-selection)
- [4. Dimensionality reduction](#4-dimensionality-reduction)
- [5. Clustering and cluster composition](#5-clustering-and-cluster-composition)
- [6. Cell-type annotation](#6-cell-type-annotation)
- [7. Differential expression analysis](#7-differential-expression-analysis)
- [8. Predictive modeling and validation](#8-predictive-modeling-and-validation)
- [9. Initial experiments](#9-initial-experiments)
- [10. Revised model comparison](#10-revised-model-comparison)
- [Conclusion](#conclusion)
- [Limitations and future directions](#limitations-and-future-directions)
- [Implementation and references](#implementation-and-references)

## 1. Dataset and metadata

The dataset **GSE293707** consists of four pooled PBMC samples containing 72,809 cells and 36,602 genes before filtering. The notebook reads the 10x Genomics filtered HDF5 expression matrices and combines them in an AnnData object, retaining the GSM accession and clinical severity as cell metadata.

| GEO accession | Clinical group | Initial cells |
| :--- | :--- | ---: |
| GSM8888963 | Healthy | 18,881 |
| GSM8888964 | Mild | 28,632 |
| GSM8888965 | Severe | 17,330 |
| GSM8888966 | Critical | 7,966 |
| **Total** | | **72,809** |

The notebook assigns severity using GSM metadata, rather than relying on the severity words in the filenames of the Severe and Critical samples.

Because each sample contains pooled cells, individual donor-level information is not available in the analysis. The large number of cells therefore does not represent an equally large number of independent biological replicates. In particular, the single Healthy pool creates a risk of pseudoreplication and makes it difficult to distinguish disease-related variation from sample-specific effects.

## 2. Quality control and filtering

The first step was to assess the quality of the cells using three metrics:

| QC metric | Description | Retention threshold |
| :--- | :--- | :--- |
| `n_genes` | Number of detected genes per cell | 300 < n_genes < 4,000 |
| `n_counts` | Total UMI counts per cell | 800 < n_counts < 30,000 |
| `mito_percent` | Percentage of counts from mitochondrial genes | < 15% |

These thresholds were used to remove low-quality cells and potential doublets. High mitochondrial content and low gene counts can indicate cell stress or damage, although these metrics alone do not establish cell quality. No dedicated doublet-detection algorithm was used.

<p align="center"><img src="Figures/output.png" width="850" alt="Violin plots of QC metrics by clinical group"></p>
<p align="center"><em>Figure 1. Distribution of detected genes, UMI counts and mitochondrial percentages across clinical groups.</em></p>

The violin plots show broadly similar distributions, with differences in the upper ranges of gene and UMI counts. These may reflect biological or technical differences among the pools.

<p align="center"><img src="Figures/output-2.png" width="500" alt="QC scatter plot of UMI counts versus detected genes"></p>
<p align="center"><em>Figure 2. Relationship between UMI counts and detected genes, colored by mitochondrial percentage.</em></p>

The scatter plot illustrates the rationale for filtering cells with low gene counts and high mitochondrial content. Following cell filtering, genes detected in fewer than three cells were removed.

| Processing stage | Cells | Genes |
| :--- | ---: | ---: |
| Initial dataset | 72,809 | 36,602 |
| After cell filtering | 63,736 | 36,602 |
| After gene filtering | 63,736 | 25,057 |
| After highly variable gene selection | 63,736 | 3,000 |

## 3. Normalization and feature selection

To reduce dimensionality and account for differences in library size, the following preprocessing steps were performed in the notebook:

1. Preserve raw counts in `adata.layers["counts"]`.
2. Select the top 3,000 highly variable genes (HVGs) using the `seurat_v3` method on raw counts, with `gsm_id` as the batch key and `subset=True`.
3. Normalize the total counts per cell to 10,000 on the selected gene subset, followed by a `log1p` transformation.
4. Store the log-normalized expression matrix in `adata.raw`.
5. Scale the working matrix, `adata.X`, to zero mean and unit variance, with `max_value=10`.

Selecting HVGs on raw counts follows the input requirement of the Seurat v3 method. Batch-aware feature selection considers variation across GSM samples, but it does not constitute batch correction or guarantee that the selected variation is biological.

Note that `adata.raw` contains **log-normalized expression**, not raw counts. Both the raw-count layer and the log-normalized snapshot are restricted to the selected HVGs after subsetting. The combined-data preprocessing is suitable for exploratory visualization, but its use before the predictive splits introduces a potential source of evaluation bias.

## 4. Dimensionality reduction

### Principal component analysis (PCA)

PCA was applied to the scaled expression matrix using the ARPACK solver. The goal was to represent the major sources of variation in a lower-dimensional space and provide a suitable representation for constructing the cell-neighborhood graph.

<p align="center"><img src="Figures/output-3.png" width="410" alt="Log-scale PCA variance ratio"> <img src="Figures/output-4.png" width="410" alt="Linear-scale PCA variance ratio"></p>
<p align="center"><em>Figures 3–4. PCA explained variance ratios on logarithmic and linear scales.</em></p>

The variance ratio plots show a sharp decrease in explained variance within the early components, followed by a gradual flattening around 15–20 PCs. Based on this qualitative assessment, 20 principal components were selected for constructing the neighborhood graph.

<p align="center"><img src="Figures/output-5.png" width="850" alt="PCA projections colored by clinical severity"></p>
<p align="center"><em>Figure 5. PCA projections colored by clinical severity.</em></p>

The PCA projections exhibit an L-shaped structure and considerable overlap among severity groups. Some differences in the distribution of cells can be observed, but the plots do not establish whether these differences are biological, technical or sample-specific.

<p align="center"><img src="Figures/output-6.png" width="410" alt="PCA colored by GSM sample"> <img src="Figures/output-7.png" width="410" alt="PCA colored by binary condition"></p>
<p align="center"><em>Figures 6–7. PCA colored by GSM sample and binary condition.</em></p>

The overlap between Healthy and Disease cells indicates that these groups are not completely separated in the displayed unsupervised projections. Since each clinical group corresponds to one pooled sample, the effects of severity and sample identity cannot be distinguished reliably.

### Neighborhood graph and UMAP

A k-nearest-neighbor graph was constructed using 15 neighbors and 20 principal components. UMAP was then computed to visualize the structure of the cell populations. The notebook also includes t-SNE as an additional exploratory visualization. Neither the PCA nor the UMAP coordinates were used as input features for the classifiers.

## 5. Clustering and cluster composition

### Leiden resolution selection

Leiden clustering was applied to the neighborhood graph to identify groups of cells with similar gene expression profiles. Five resolution parameters were evaluated: 0.1, 0.2, 0.4, 0.6 and 0.8.

<p align="center"><img src="Figures/output-8.png" width="900" alt="UMAP plots at five Leiden resolutions"></p>
<p align="center"><em>Figure 8. Leiden clustering at different resolution parameters.</em></p>

At lower resolutions, several populations are merged into larger clusters, while higher resolutions produce finer partitions. Resolution 0.4 was selected as a reasonable balance between visual interpretability and cluster granularity. This choice was based on qualitative inspection rather than a quantitative cluster-stability analysis.

<p align="center"><img src="Figures/output-10.png" width="530" alt="Final UMAP showing 18 Leiden clusters"></p>
<p align="center"><em>Figure 9. Final Leiden clustering at resolution 0.4, yielding 18 clusters.</em></p>

### Cluster composition by condition

The fractions of Healthy and Disease cells within each cluster were computed using a row-normalized cross-tabulation.

<p align="center"><img src="Figures/output-9.png" width="680" alt="Healthy and Disease fractions within Leiden clusters"></p>
<p align="center"><em>Figure 10. Cluster composition by binary condition.</em></p>

Some clusters contain a higher proportion of Disease cells, whereas others contain more Healthy cells or a mixture of both. These patterns motivate further cell-type-specific investigation. However, the fractions are descriptive and depend on the unequal pool sizes; they are not a replicated donor-level comparison of cell-type abundance.

## 6. Cell-type annotation

### Marker gene analysis

To characterize the clusters, genes were ranked by comparing each cluster against the remaining cells using the Wilcoxon rank-sum test and Benjamini–Hochberg correction on the log-normalized expression matrix.

<p align="center"><img src="Figures/output-11.png" width="850" alt="Ranked marker genes for each Leiden cluster"></p>
<p align="center"><em>Figure 11. Top-ranked marker genes for each cluster (cluster versus rest).</em></p>

The ranked genes provide initial biological clues about cluster identity. For example, expression of LYZ and S100A8 can support a monocyte annotation, while NKG7 and GNLY are associated with cytotoxic or NK populations.

<p align="center"><img src="Figures/output-12.png" width="1000" alt="Dot plot of ranked cluster markers"></p>
<p align="center"><em>Figure 12. Dot plot of ranked marker genes across clusters. Dot size represents the fraction of expressing cells; color represents mean expression.</em></p>

<p align="center"><img src="Figures/output-13.png" width="850" alt="Heatmap of ranked marker expression"></p>
<p align="center"><em>Figure 13. Heatmap of marker expression across clusters.</em></p>

<p align="center"><img src="Figures/output-14.png" width="1000" alt="Stacked violin plots of ranked marker genes"></p>
<p align="center"><em>Figure 14. Additional marker expression visualization using stacked violin plots.</em></p>

These visualizations support qualitative interpretation of cluster identities and transcriptional similarities, but they do not independently validate the annotations.

### Marker-based annotation

The implemented annotation defines seven canonical marker panels and uses `sc.tl.score_genes` to calculate a score for each panel using available genes. Panel scores are averaged within each Leiden cluster, and the label with the highest mean score is assigned to all cells in that cluster.

| Assigned cell group | Marker panel | Cells |
| :--- | :--- | ---: |
| Monocytes | LYZ, S100A8, S100A9, FCN1 | 24,162 |
| NK cells | NKG7, GNLY, GZMB, PRF1 | 19,023 |
| T cells | CD3D, TRAC, IL7R, LTB | 14,350 |
| B cells | MS4A1, CD79A, CD74 | 4,049 |
| Cycling | MKI67, PCNA, STMN1 | 1,137 |
| Platelets | PPBP, PF4, GP9 | 703 |
| Dendritic | FCER1A, CLEC10A, HLA-DRA | 312 |
| **Total** | | **63,736** |

The annotation identifies broad cell groups, rather than independently assigning CD4/CD8 T-cell subtypes, monocyte subtypes or plasma cells. Cycling denotes a proliferative cell state rather than a distinct immune lineage. As the annotation relies on the selected HVGs and combined dataset, rare or ambiguous populations may not be represented accurately.

## 7. Differential expression analysis

Differential expression (DE) was performed separately within each annotated cell group to identify genes that distinguish Disease cells (Mild, Severe and Critical combined) from Healthy cells. The resulting features were used for downstream predictive modeling.

The exploratory analysis used the following settings:

| Parameter | Value |
| :--- | :--- |
| Statistical test | Wilcoxon rank-sum |
| Multiple-testing correction | Benjamini–Hochberg |
| Minimum cells per condition | 50 |
| Adjusted p-value threshold | < 0.01 |
| Absolute log fold change threshold | > 0.5 |
| Expression matrix | Log-normalized `adata.raw` (3,000 HVGs) |

| Cell group | Exploratory DEG entries | Maximum selected features |
| :--- | ---: | ---: |
| Monocytes | 556 | 200 |
| B cells | 202 | 200 |
| T cells | 194 | 194 |
| NK cells | 173 | 173 |
| Dendritic | 50 | 50 |
| Platelets | 17 | 17 |
| Cycling | 15 | 15 |
| **Total** | **1,207** | |

The total counts gene–cell-type entries, not necessarily unique genes. For modeling, the first 200 available genes per group were retained at most, and groups with fewer than 10 features were skipped.

An IG/TR exclusion was attempted to remove immunoglobulin and T-cell receptor genes. However, the code slices the working AnnData variables and subsequently performs DE with `use_raw=True`; the retained raw variable axis may therefore bypass the intended exclusion.

Due to the lack of independent biological replicates, cell-level DE results are treated as exploratory feature selection rather than statistically robust condition-level inference. Importantly, these DEG lists were generated using the full dataset, before the predictive train/test splits.

## 8. Predictive modeling and validation

### Classification task

The models predict the binary condition of an individual cell from its selected gene expression features:

- **Healthy (0):** cells from the Healthy pool.
- **Disease (1):** cells from the Mild, Severe and Critical pools.

Each cell group is modeled separately. The input is a cell-by-gene matrix from `adata.X`, not an averaged expression profile per sample or patient.

### Leave-One-Severity-Out (LOSO) strategy

To evaluate the models across disease severity groups, Healthy cells were shuffled once per cell group using random seed 42 and divided into two non-overlapping halves. In each fold, all cells from one disease severity were held out for testing, while cells from the other two severities were used for training.

| Held-out severity | Training set | Test set |
| :--- | :--- | :--- |
| Mild | Healthy half A + Severe + Critical | Healthy half B + Mild |
| Severe | Healthy half A + Mild + Critical | Healthy half B + Severe |
| Critical | Healthy half A + Mild + Severe | Healthy half B + Critical |

The same Healthy halves are reused across folds. Cell IDs are checked for overlap, and a `StandardScaler` is fitted on each outer training set and applied to the corresponding test set. However, the original input matrix has already undergone global scaling and feature selection.

This evaluation holds out a complete disease severity pool, but it does not hold out independent Healthy donors. Both Healthy halves originate from the same pooled sample. As a result, the design cannot establish independent donor-level generalization or eliminate all sources of leakage.

### Models and metrics

| Model | Initial exploration | Revised comparison |
| :--- | :---: | :---: |
| Linear Discriminant Analysis (LDA) | Yes | Yes |
| Logistic Regression | Yes | Yes |
| Linear SVM | Yes | Yes |
| Standard MLP | Yes | — |
| Advanced Neural Network (ResMLP) | Yes | Yes |
| TabNet | Yes | — |

ROC-AUC and accuracy are the main reported evaluation metrics. AUC is calculated using the positive-class probabilities or decision scores, as appropriate for each model.

## 9. Initial experiments

### Standard MLP

The baseline MLP consists of a 64-unit hidden layer with ReLU and dropout (0.2), followed by a single output logit. The displayed experiment uses Adam with a learning rate of 0.0003, binary cross-entropy with logits, a batch size of 256, 150 epochs and a stratified 20% internal validation split.

<p align="center"><img src="Figures/output-15.png" width="410" alt="MLP training and validation loss"> <img src="Figures/output-16.png" width="410" alt="MLP ROC curve"></p>
<p align="center"><em>Figures 15–16. MLP training curve and ROC curve for an exploratory T-cell experiment with Critical held out.</em></p>

The reported test accuracy is 0.964, with an AUC of 0.995. This experiment uses 194 features, 10,826 outer training cells and 3,524 test cells. Training loss decreases from 0.6522 to 0.0020, while validation loss decreases from 0.5680 to 0.0404. The widening gap during later epochs suggests overfitting in loss despite high reported discrimination. These metrics refer to one task rather than the overall performance across all cell groups.

### Advanced Neural Network (ResMLP)

A residual MLP was implemented to investigate whether a deeper architecture could improve performance. It includes fully connected layers, batch normalization, GELU activations, dropout and residual connections.

<p align="center"><img src="Figures/output-17.png" width="410" alt="Exploratory ResMLP loss curves"> <img src="Figures/output-18.png" width="410" alt="Exploratory ResMLP validation AUC and accuracy"></p>
<p align="center"><em>Figures 17–18. Training loss and internal validation metrics from an exploratory residual-network run.</em></p>

<p align="center"><img src="Figures/output-19.png" width="450" alt="Exploratory ResMLP ROC curve"></p>
<p align="center"><em>Figure 19. ROC curve for the exploratory advanced neural network.</em></p>

The saved curves indicate rapid convergence and high internal validation AUC. They do not establish generalization to independent donors, since the internal validation is cell-level and the selected gene features were derived from the full dataset.

### TabNet

TabNet was explored as an attention-based model for tabular data. Its feature-selection masks offer a possible way to investigate the importance of input features.

<p align="center"><img src="Figures/output-20.png" width="410" alt="TabNet training history"> <img src="Figures/output-21.png" width="410" alt="TabNet ROC curve"></p>
<p align="center"><em>Figures 20–21. Exploratory TabNet training history and ROC curve.</em></p>

The stored initial result table contains two TabNet runs labeled T cells / Critical, rather than a comprehensive benchmark across severity folds. TabNet was not included in the revised four-model comparison.

### Initial, leakage-affected comparison

<p align="center"><img src="Figures/output-22.png" width="650" alt="Initial comparison of AUC across six model families"></p>
<p align="center"><em>Figure 22. Initial AUC comparison across exploratory model runs.</em></p>

The initial results appear exceptionally strong. However, the DEG features were identified using the entire dataset, allowing information from the held-out cells to influence feature selection. The initial result table also contains 15 entries, all labeled T cells / Critical, with repeated neural-network experiments. The plot therefore does not represent independent folds across all cell groups or a complete six-model benchmark.

## 10. Revised model comparison

### Approach and remaining leakage

The revised modeling approach trains LDA, Logistic Regression, Linear SVM and ResMLP using identical outer splits for each cell group and held-out severity. This improves the consistency of comparisons between models.

The final ResMLP uses the following configuration:

| Parameter | Value |
| :--- | :--- |
| Hidden dimension | 128 |
| Residual blocks | 3 |
| Activation and normalization | GELU, BatchNorm |
| Dropout | 0.25 |
| Loss | Weighted BCEWithLogitsLoss |
| Optimizer | AdamW |
| Learning rate | 0.0002 |
| Weight decay | 0.0001 |
| Scheduler | CosineAnnealingLR |
| Batch size | 256 |
| Maximum epochs | 60 |
| Early stopping patience | 12 |
| Gradient clipping | 1.0 |
| Internal validation | Stratified 20% cell split |

Logistic Regression and Linear SVM use balanced class weights; Logistic Regression uses `max_iter=2000`. The ResMLP restores the checkpoint with the best internal validation loss.

**The revised approach is not leakage-free.** It still reads `phase7_EXPLORATORY_significant_DEG.csv`, generated from the full dataset, and does not recompute the gene list inside the training folds. Global HVG selection, annotation and scaling also precede the outer splits, while the Healthy pool remains shared between training and test. Although identical splits improve model comparability, the magnitude of the remaining bias has not been measured. The saved filename `phase8_ALL_models_no_leakage.csv` should not be interpreted literally.

### Overall AUC distribution

<p align="center"><img src="Figures/output-23.png" width="650" alt="Revised AUC distribution for four classifiers"></p>
<p align="center"><em>Figure 23. Reported AUC distributions for the revised four-model comparison.</em></p>

The revised comparison reports a wider distribution of AUC values than the initial exploratory experiment. This is consistent with the broader range of reported tasks, but it does not demonstrate that feature leakage has been eliminated or quantify its impact.

### Performance across cell types

<p align="center"><img src="Figures/output-24.png" width="780" alt="Mean AUC heatmap by cell type and model"></p>
<p align="center"><em>Figure 24. Reported mean AUC per cell group and model.</em></p>

The reported heatmap shows high discrimination for several immune populations, particularly Dendritic cells, Monocytes, T cells and NK cells. Logistic Regression achieves the highest displayed cell-group AUC (0.998) in Dendritic cells. ResMLP achieves 0.995 in Monocytes and 0.946 in Cycling cells, compared with 0.902 for Linear SVM and 0.907 for Logistic Regression in the latter group.

These results suggest that selected expression features contain information useful for discriminating the observed pools. The higher AUC of ResMLP in Cycling cells motivates investigation of nonlinear relationships, but does not by itself establish a nonlinear biological mechanism.

### Performance across held-out disease severities

<p align="center"><img src="Figures/output-25.png" width="680" alt="Mean AUC heatmap by held-out severity and model"></p>
<p align="center"><em>Figure 25. Reported mean AUC for each held-out disease severity.</em></p>

| Held-out group | ResMLP | LDA | Linear SVM | Logistic Regression |
| :--- | ---: | ---: | ---: | ---: |
| Mild | 0.978 | 0.963 | 0.962 | 0.966 |
| Severe | 0.960 | 0.950 | 0.953 | 0.959 |
| Critical | 0.962 | 0.958 | 0.959 | 0.961 |

The highest reported mean AUC is observed when Mild is held out. Severe shows slightly lower values across the models, whereas Critical remains similar to Severe. These comparisons concern binary discrimination of Healthy versus a held-out disease pool, not prediction of severity itself. Since there is only one pool per clinical severity, differences cannot be attributed uniquely to disease biology.

### Final model ranking and practical implications

| Model | Reported mean ROC-AUC | Reported mean accuracy |
| :--- | ---: | ---: |
| Advanced Neural Network (ResMLP) | **0.966869** | 88.69% |
| Logistic Regression | 0.962160 | **91.22%** |
| Linear SVM | 0.958106 | 90.93% |
| LDA | 0.957028 | 90.68% |

ResMLP has the highest reported overall AUC, while Logistic Regression achieves the highest reported accuracy. The difference in mean AUC between the two models is approximately 0.0047. Given its simpler architecture and accessible gene coefficients, Logistic Regression provides a practical baseline for further investigation. The results do not establish statistically significant differences between the models.

**Reproducibility note:** These numbers and figures are retained from the saved notebook outputs and the report. The final plotting and summary cells reference `df` without explicitly reloading the revised results CSV in that section. A clean re-execution is required to verify the exact data lineage and reproducibility of the summaries.

## Conclusion

This project establishes an exploratory scRNA-seq analysis pipeline, starting from pooled PBMC count matrices and proceeding through quality control, dimensionality reduction, clustering, marker-based annotation, differential expression and predictive modeling.

The reported results show that classical linear models can be competitive with more complex neural networks when applied to selected gene expression features. Several immune populations exhibit high reported discrimination between the Healthy and Disease pools, providing potential directions for further biological investigation.

However, the limited biological replication and remaining feature leakage prevent strong conclusions about patient-level prediction, universal disease signatures or clinical utility. Independent donor-level validation is necessary before interpreting the selected genes as robust biomarkers.

## Limitations and future directions

| Limitation | Proposed improvement |
| :--- | :--- |
| One pooled sample per clinical group | Collect multiple independent donors for each condition, including Healthy controls. |
| Pseudoreplication in differential expression | Use donor-by-cell-type pseudobulk analysis when donor-resolved counts are available. |
| Full-data DEG selection and global preprocessing | Fit feature selection and preprocessing inside the training folds; use independent donor-grouped evaluation. |
| Sample identity confounded with severity | Assess batch effects using replicated samples; evaluate integration methods cautiously. |
| Broad marker-based labels | Refine annotations using appropriate references and independent checks. |
| Class imbalance and correlated features | Explore regularization, including Elastic Net logistic regression, and evaluate class-specific metrics. |
| Unverified result-table lineage | Re-execute the notebook from a clean state and explicitly load the final results CSV before generating figures. |
| Lack of external validation | Test models and candidate gene signatures on independent donor-resolved datasets. |

## Implementation and references

The workflow is implemented in Python using Scanpy, AnnData, NumPy, pandas, scikit-learn, PyTorch, PyTorch TabNet, Matplotlib and seaborn. The main entry point is [`bioinformatics-project.ipynb`](bioinformatics-project.ipynb), which contains the data loading steps, preprocessing, model definitions and saved outputs. The notebook requires access to the dataset archive and the packages listed in its installation cell; intermediate `.h5ad` and CSV files are generated during execution.

The descriptions above follow the executable notebook and its saved outputs. No new experiments or corrected performance estimates are claimed.

- [NCBI GEO: GSE293707](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293707) — source dataset.
- [A Systematic Evaluation of Supervised Machine Learning Algorithms for Cell Phenotype Classification Using Single-Cell RNA Sequencing Data](https://doi.org/10.3389/fgene.2022.836798) — *Frontiers in Genetics* (2022), PMID 35281805. A related benchmark for cell phenotype classification, not an independent validation of the present disease-classification task.
