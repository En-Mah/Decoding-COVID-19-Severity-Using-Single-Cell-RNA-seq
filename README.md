# Single-Cell RNA-seq Analysis of COVID-19 PBMCs

An exploratory end-to-end single-cell RNA sequencing (scRNA-seq) workflow, from quality control to cell-level Healthy-versus-Disease classification. Clinical severity is used to define held-out disease pools, not as a four-class prediction target.

Implementation: [bioinformatics-project.ipynb](bioinformatics-project.ipynb), blob `84f1807c79e853cbd6c9b39d1f93ad966bd419d8`. The documentation follows executable code and saved outputs rather than conflicting notebook Markdown. Experiments have not been rerun.

## Phase 1 — Dataset and metadata

[GSE293707](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293707), PBMCs, 72,809 cells × 36,602 genes. The input consists of 10x filtered HDF5 matrices.

<<<<<<< HEAD
| GSM | Clinical pool | Initial cells |
|---|---|---:|
| GSM8888963 | Healthy | 18,881 |
| GSM8888964 | Mild | 28,632 |
| GSM8888965 | Severe | 17,330 |
| GSM8888966 | Critical | 7,966 |
=======
# Dataset Overview
>>>>>>> 9badccb40f4a04c409fcf3d9aa64e5249a3f2b59

The notebook maps GSM8888965 and GSM8888966 using metadata rather than the swapped severity words in the filenames. Each condition has one pooled sample. Cells are not independent biological replicates; sample identity, condition and possible technical effects are confounded.

## Phase 2 — Quality control

Calculate detected genes, UMI counts and mitochondrial count percentage. Retain cells satisfying `300 < n_genes < 4000`, `800 < n_counts < 30000`, and `mito_percent < 15`. These thresholds identify potential low-quality cells and doublets, not confirmed doublets. Remove genes detected in fewer than three cells. Result: 63,736 cells × 25,057 genes.

<p align="center"><img src="Figures/output-2.png" width="450" alt="QC scatter"></p>

QC scatter: relationship between UMI counts and detected genes, colored by mitochondrial percentage.

## Phase 3 — HVGs, normalization and scaling

1. Preserve raw counts in `adata.layers['counts']`.
2. Select 3,000 HVGs with Seurat v3, `layer='counts'`, `batch_key='gsm_id'`, `subset=True`.
3. Normalize totals to 10,000 **after subsetting to HVGs**, and apply `log1p`.
4. Store log-normalized expression in `adata.raw` (not raw counts).
5. Scale `adata.X` with `max_value=10` for PCA.

Batch-aware HVG selection is not batch correction. The preprocessing is fitted on the combined dataset, before ML splits. DE and annotation are also restricted to the selected HVGs.

## Phase 4 — PCA, neighbors and UMAP

PCA with ARPACK; select 20 PCs based on qualitative scree-plot inspection. Build a 15-nearest-neighbor graph and compute UMAP. The notebook also includes t-SNE visualization. Neither PCA nor UMAP is used as the classifier input.

<p align="center"><img src="Figures/output-3.png" width="380"><img src="Figures/output-4.png" width="380"></p>
<p align="center"><img src="Figures/output-5.png" width="850"></p>
<p align="center"><img src="Figures/output-6.png" width="380"><img src="Figures/output-7.png" width="380"></p>

<<<<<<< HEAD
PCA variance and projections show overlap across pools. They do not establish whether observed differences originate from biology or technical effects.
=======
<p align="center">
  <img src="Figures/output-2.png" width="450">
</p>

>>>>>>> 9badccb40f4a04c409fcf3d9aa64e5249a3f2b59

## Phase 5 — Leiden clustering

Evaluate resolutions 0.1, 0.2, 0.4, 0.6 and 0.8. Resolution 0.4 is selected qualitatively, yielding 18 clusters. No quantitative stability test is reported. Leiden operates on the neighborhood graph, not 2D UMAP coordinates.

<p align="center"><img src="Figures/output-8.png" width="850"></p>
<p align="center"><img src="Figures/output-10.png" width="450"></p>
<p align="center"><img src="Figures/output-9.png" width="650"></p>

Cluster composition is a row-normalized crosstab of Healthy/Disease cells within each cluster, not a replicated donor-level abundance comparison.

## Phase 6 — Marker analysis and cell-type annotation

Cluster-versus-rest markers: Wilcoxon rank-sum, Benjamini–Hochberg correction, log-normalized `adata.raw`. Ranked-marker dot plots, heatmaps and stacked violins provide exploratory visualization.

<p align="center"><img src="Figures/output-11.png" width="550"></p>
<p align="center"><img src="Figures/output-12.png" width="1000"></p>
<p align="center"><img src="Figures/output-13.png" width="950"></p>
<p align="center"><img src="Figures/output-14.png" width="1000"></p>

For annotation, `sc.tl.score_genes` scores available genes in seven marker panels. The highest mean panel score within each Leiden cluster determines the cluster label.

| Label | Marker panel | Cells |
|---|---|---:|
| Monocytes | LYZ, S100A8, S100A9, FCN1 | 24,162 |
| NK_cells | NKG7, GNLY, GZMB, PRF1 | 19,023 |
| T_cells | CD3D, TRAC, IL7R, LTB | 14,350 |
| B_cells | MS4A1, CD79A, CD74 | 4,049 |
| Cycling | MKI67, PCNA, STMN1 | 1,137 |
| Platelets | PPBP, PF4, GP9 | 703 |
| Dendritic | FCER1A, CLEC10A, HLA-DRA | 312 |

Labels are provisional; CD4/CD8, monocyte subtypes and plasma cells are not separately assigned. Cycling is a cell state. Annotation uses the combined dataset.

## Phase 7 — Exploratory differential expression

Compare Disease (all three severity groups) versus Healthy within each annotated cell group, on log-normalized `adata.raw`. Use Wilcoxon rank-sum with Benjamini–Hochberg correction, at least 50 cells per condition, adjusted p < 0.01 and absolute log fold change > 0.5.

| Cell group | DEG entries | Maximum selected ML features |
|---|---:|---:|
| Monocytes | 556 | 200 |
| B_cells | 202 | 200 |
| T_cells | 194 | 194 |
| NK_cells | 173 | 173 |
| Dendritic | 50 | 50 |
| Platelets | 17 | 17 |
| Cycling | 15 | 15 |

Total: 1,207 gene–cell-type entries, not necessarily unique genes. The modeling code takes the first 200 available DEGs per group and skips groups with fewer than 10. DE is exploratory, not replicated condition-level inference. The intended IG/TR filter slices `adata.X` variables, whereas `use_raw=True` accesses the retained raw variable axis, so the intended exclusion is not guaranteed.

## Phases 8–10 — Predictive modeling and evaluation

### Target and outer splits

Input: individual cells × selected genes from globally scaled `adata.X`, not sample averages. Target: Healthy = 0, Disease = 1. Healthy cells are shuffled once per cell group with seed 42, then divided into disjoint halves reused in three folds.

| Held-out severity | Training | Test |
|---|---|---|
| Mild | Healthy half + Severe + Critical | Other Healthy half + Mild |
| Severe | Healthy half + Mild + Critical | Other Healthy half + Severe |
| Critical | Healthy half + Mild + Severe | Other Healthy half + Critical |

This is leave-one-disease-severity-out, not leave-one-donor-out or four-fold leave-one-GSM-out. `StandardScaler` is fitted on outer training cells and applied to test cells, but the input was already globally scaled and clipped.

### Initial exploration

Six model families were explored: LDA, Logistic Regression, Linear SVM, MLP, ResMLP and TabNet. The saved initial result table contains 15 entries, all labeled T_cells / Critical, including repeated neural-network experiments. It is not a comprehensive benchmark across cell groups or folds.

<p align="center"><img src="Figures/output-15.png" width="380"><img src="Figures/output-16.png" width="380"></p>

The standard MLP has 64 hidden units, ReLU, dropout 0.2 and one logit. The displayed run uses Adam (lr 0.0003), BCEWithLogitsLoss, batch size 256, 150 epochs and stratified internal validation (20%). Reported test accuracy 0.964, AUC 0.995, on T cells / Critical (194 genes, 10,826 outer training cells, 3,524 test cells). Final training and validation losses are 0.0020 and 0.0404; the late gap suggests overfitting in loss.

<p align="center"><img src="Figures/output-17.png" width="380"><img src="Figures/output-18.png" width="380"></p>
<p align="center"><img src="Figures/output-19.png" width="450"></p>

These earlier ResMLP training/validation and ROC plots describe exploratory runs, not independent validation.

<p align="center"><img src="Figures/output-20.png" width="380"><img src="Figures/output-21.png" width="380"></p>

TabNet was explored in the initial experiments but excluded from the final common-split comparison.

<<<<<<< HEAD
<p align="center"><img src="Figures/output-22.png" width="550"></p>
=======
<p align="center">
  <img src="Figures/output-3.png" width="450">
</p>

>>>>>>> 9badccb40f4a04c409fcf3d9aa64e5249a3f2b59

Initial AUC comparison: affected by global feature selection and repeated runs of one labeled task.

### Revised four-model comparison

All four models use the same outer split per cell group and held-out severity. LDA uses defaults; Logistic Regression uses `max_iter=2000` and balanced class weights; LinearSVC uses balanced class weights. ResMLP uses an input projection to 128 units, batch normalization, GELU, dropout 0.25, three residual blocks and one output logit. Training uses weighted BCEWithLogitsLoss, AdamW (lr 0.0002, weight decay 0.0001), cosine annealing, gradient clipping 1.0, batch size 256, at most 60 epochs and early stopping patience 12. Internal validation is a stratified 20% cell split; restore the best validation-loss checkpoint.

**Residual leakage:** Both versions load `phase7_EXPLORATORY_significant_DEG.csv`, generated using all cells. The DEG list is selected before the severity loop. No training-fold-only DEG recomputation is implemented, despite a contradictory notebook Markdown statement. The Healthy pool is shared between training and test; global HVG selection, annotation and scaling also use held-out data. Disjoint cell IDs and common model splits improve comparability but do not establish leakage-free evaluation. The output filename `phase8_ALL_models_no_leakage.csv` is misleading.

<p align="center"><img src="Figures/output-23.png" width="550"></p>
<p align="center"><img src="Figures/output-24.png" width="650"></p>
<p align="center"><img src="Figures/output-25.png" width="550"></p>

The saved heatmaps report the largest displayed cell-group AUC for Logistic Regression on Dendritic cells (0.998). ResMLP reaches 0.995 on Monocytes and 0.946 on Cycling. T and NK groups also have high reported AUC. ResMLP mean AUC by held-out pool: Mild 0.978, Severe 0.960, Critical 0.962. These are binary discrimination results, not severity prediction or validated biomarkers.

<<<<<<< HEAD
| Model | Reported mean AUC | Reported mean accuracy |
|---|---:|---:|
| AdvancedNN_ResMLP | 0.966869 | 0.886894 |
| LogReg | 0.962160 | 0.912174 |
| LinearSVM | 0.958106 | 0.909272 |
| LDA | 0.957028 | 0.906846 |
=======
<p align="center">
  <img src="Figures/output-4.png" width="450">
</p>

>>>>>>> 9badccb40f4a04c409fcf3d9aa64e5249a3f2b59

The stored final summary uses arithmetic means grouped by model. Final plotting/summary cells reference `df` without explicitly reloading the revised CSV in that section; a clean re-execution is needed to verify provenance. ResMLP has the highest reported AUC, while Logistic Regression has the highest reported accuracy. No statistical significance or independent donor performance is established.

## Limitations and future work

- Four pooled samples, no donor-resolved validation, and pseudoreplication.
- Full-data DE feature selection, global preprocessing and annotation; shared Healthy pool.
- Cell-level predictions do not establish patient-level diagnosis or four-class severity classification.
- Repeated initial runs and notebook-state-dependent final summaries require clean re-execution.
- Collect multiple independent donors per condition; use donor-grouped outer and inner splits, training-only feature selection and fitted preprocessing, and independent external validation.
- Use donor-by-cell-type pseudobulk for replicated DE when donor-resolved counts are available. Evaluate batch correction cautiously; severity and pool are confounded.
- Explore elastic-net logistic regression and candidate gene signatures; validate any interpretation independently. Cross-sectional severity categories do not establish temporal trajectories.

<<<<<<< HEAD
## Conclusion

The project demonstrates an exploratory scRNA-seq pipeline and cell-level binary modeling. Linear models were competitive with deeper models in the reported experiments. The results are potentially optimistic and do not establish leakage-free prediction, independent donor generalization, validated biomarkers or causal biological mechanisms.
=======
Based on both plots, **20 PCs** were selected for downstream analysis.

---

# Phase 4 — PCA Visualization and Global Data Structure

After PCA, we visualized the data in 2D using PC1 and PC2 to understand global structure and how severity groups relate to each other.

---

## Figure 4 — PCA colored by clinical severity

<p align="center">
  <img src="Figures/output-5.png" width="850">
</p>


### Interpretation

Several important observations can be made:

- The PBMC dataset shows the typical "L-shaped" structure in PCA space
- Severity groups strongly overlap, meaning there is no trivial separation
- However, a gradual shift can be observed from Healthy to more severe groups

This suggests that severity effects exist, but are subtle and mixed with cell-type-driven variation.

---

## Figure 5 — PCA colored by GSM sample ID

<p align="center">
  <img src="Figures/output-6.png" width="450">
</p>


### Interpretation

This plot highlights a key experimental limitation:

- Each severity corresponds to exactly one pooled sample
- Some structure may reflect sample-specific or donor-specific variation

This is important because it means later machine learning models may accidentally learn sample identity rather than disease biology if validation is not designed carefully.

---

## Figure 6 — PCA colored by binary condition (Healthy vs Disease)

<p align="center">
  <img src="Figures/output-7.png" width="450">
</p>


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

<p align="center">
  <img src="Figures/output-8.png" width="850">
</p>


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

<p align="center">
  <img src="Figures/output-10.png" width="450">
</p>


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

<p align="center">
  <img src="Figures/output-9.png" width="650">
</p>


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

<p align="center">
  <img src="Figures/output-11.png" width="550">
</p>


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

<p align="center">
  <img src="Figures/output-12.png" width="1550">
</p>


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

<p align="center">
  <img src="Figures/output-13.png" width="950">
</p>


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

<p align="center">
  <img src="Figures/output-14.png" width="1550">
</p>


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






---

# Phase 7 — Feature Engineering and Machine Learning Preparation

After clustering and marker-based annotation, the next step was to prepare the dataset for supervised machine learning.

The main goal of this phase was:

Predict whether a cell belongs to **Healthy** or **Disease**  
based on its gene expression profile.

However, scRNA-seq data introduces several challenges that make ML non-trivial:

- Extremely high dimensionality (thousands of genes)
- Strong cell-type effects (cell identity dominates variation)
- Batch/sample structure (each severity = one pooled sample)
- High risk of **data leakage** if preprocessing is done incorrectly

Because of these issues, Phase 7 focuses on building a careful, structured ML-ready dataset.

---

## 7.1 Defining the ML target labels

Two label formats were created:

### 1) Binary classification
- **Healthy**
- **Disease** (Mild + Severe + Critical)

This binary setup was used for most of the models because it is:

- statistically more stable
- less sensitive to class imbalance
- easier to evaluate under LOSO cross-validation

---

### 2) Severity-based grouping (optional downstream)
Although the final models were mainly trained in binary mode,
the dataset still contains severity metadata:

- Healthy
- Mild
- Severe
- Critical

This makes it possible to later evaluate whether models generalize across severities.

---

## 7.2 Dimensionality reduction is not enough for ML

Although PCA and UMAP reduce dimensionality, they are **not used as ML features** here.

Why?

Because PCA/UMAP embeddings are:

- optimized for visualization
- sensitive to batch structure
- not stable across different splits
- not biologically interpretable

Instead, the models were trained directly on gene-level features.

---

## 7.3 Selecting informative genes (Feature Selection)

Training models on all ~25,000 genes is not efficient and can lead to:

- heavy overfitting
- unstable models
- poor generalization
- extremely slow training

So we performed feature selection.

The main approach used was:

### Differential Expression (DEG-based selection)

For each cell type / cluster group, genes were ranked by:

- differential expression between Healthy and Disease

Then the top genes were selected as model input features.

This is a biologically meaningful approach because:

- it prioritizes genes that change under disease
- it reduces noise
- it produces interpretable features

---

## 7.4 Avoiding data leakage (critical step)

In scRNA-seq ML pipelines, the most common mistake is:

performing DEG selection using the full dataset  
and then evaluating on a held-out fold

This leaks information because the test fold influences the selected genes.

To avoid this, the pipeline was designed so that:

- DEG selection happens only on the training split
- the selected gene list is then applied to the validation/test split

This is essential to produce realistic AUC values.

---

## 7.5 Cross-validation strategy (LOSO)

A major limitation of the dataset is that:

- each severity group corresponds to a single pooled sample (one GSM)

This means random train/test splits would strongly overestimate performance.

So instead, the project used:

### Leave-One-Sample-Out (LOSO) cross-validation

In LOSO:

- one GSM sample is completely held out as test
- the model is trained on the remaining samples
- this is repeated for all samples

This is the most appropriate evaluation strategy for this dataset, because it:

- tests generalization across biological samples
- reduces sample-identity learning
- simulates real-world deployment more realistically

---

## 7.6 Models prepared for training

After feature selection and dataset structuring, multiple models were trained:

### Classical models
- LDA
- Logistic Regression
- Linear SVM

### Neural models (explored later)
- MLP
- Advanced NN (ResMLP-style)
- TabNet

---

## 7.7 Why Phase 7 matters

Phase 7 is the bridge between:

**single-cell analysis**
and  
**machine learning**

This phase ensures that:

- ML results are not artificially inflated
- the gene features are biologically meaningful
- the evaluation is sample-aware and realistic

This sets the foundation for the next phases, where multiple models are trained, tuned, and compared.

---








---

# Phase 8 — Neural Network Models (MLP + Advanced NN)

After preparing the ML-ready dataset in Phase 7, we trained neural network models to predict **Disease vs Healthy** using the selected gene features.  
This phase focuses on training behavior, convergence, and evaluation using ROC curves.

---

## 8.1 Baseline Model: MLP (Multi-Layer Perceptron)

The first deep learning model tested was a standard **MLP**.  
This model acts as a baseline neural network classifier.

### Figure 1 — MLP Training Curve
<p align="center">
  <img src="Figures/output-15.png" width="450">
</p>


From the training curve:

- The training loss decreases rapidly in the first epochs.
- Validation loss follows the same pattern.
- Both curves stabilize smoothly.
- No strong divergence is observed.

This indicates:

stable convergence  
no major overfitting  
the engineered features contain strong predictive signal

---

### Figure 2 — ROC Curve (MLP)
<p align="center">
  <img src="Figures/output-16.png" width="450">
</p>


The ROC curve is close to the top-left corner, meaning:

- very low false positive rate
- very high true positive rate

The MLP achieves a near-perfect AUC, showing that the dataset is highly separable.

---

## 8.2 Advanced Neural Network (Residual MLP)

To explore whether a more powerful architecture improves performance, we implemented an **advanced neural network**, inspired by residual MLP designs.

This architecture includes:

- deeper layers
- dropout regularization
- normalization
- residual connections

---

### Figure 3 — Advanced NN Training Loss
<p align="center">
  <img src="Figures/output-17.png" width="450">
</p>


This figure shows:

- rapid drop in training loss
- validation loss stabilizing early (around epoch 10)
- small generalization gap

This suggests:

- strong feature signal
- faster convergence compared to standard MLP
- stable generalization

---

### Figure 4 — Validation Metrics (AUC & Accuracy)
<p align="center">
  <img src="Figures/output-18.png" width="450">
</p>


This plot tracks:

- validation AUC
- validation accuracy

The results show:

- AUC reaches ~1.0 very quickly
- accuracy stabilizes near ~0.97–0.98

This indicates the model learns the Healthy vs Disease boundary very efficiently.

---

### Figure 5 — ROC Curve (Advanced NN)
<p align="center">
  <img src="Figures/output-19.png" width="450">
</p>


The advanced model also achieves near-perfect AUC, similar to MLP.  
This suggests that the engineered features are already highly informative and linearly separable, so deep nonlinear capacity adds only a small improvement.

---

# Phase 9 — TabNet Model (Attention-Based Learning)

In Phase 9, we trained **TabNet**, a deep learning model designed specifically for tabular data.

TabNet is useful because it:

- learns attention masks
- selects features dynamically
- improves interpretability of feature importance

---

### Figure 6 — TabNet Training History
<p align="center">
  <img src="Figures/output-20.png" width="450">
</p>


This figure shows:

- training loss decreasing steadily
- validation AUC increasing rapidly
- AUC reaching near 1.0 early

TabNet converges quickly and performs extremely well on this dataset.

---

### Figure 7 — ROC Curve (TabNet)
<p align="center">
  <img src="Figures/output-21.png" width="450">
</p>


The ROC curve again demonstrates excellent performance.

However, TabNet tends to show slightly more variability across folds compared to simpler linear models, which becomes clearer in Phase 10.

---

# Phase 10 — Model Comparison & Stratified Performance Analysis

In this phase, we compared all models trained so far:

- LDA
- Logistic Regression
- Linear SVM
- MLP
- Advanced NN (Residual MLP)
- TabNet

Evaluation is performed using AUC as the main metric.

---

## 10.1 Overall Model Performance (AUC)

### Figure 8 — Model Comparison (AUC)
<p align="center">
  <img src="Figures/output-22.png" width="550">
</p>


This plot shows that:

- Logistic Regression and Linear SVM achieve extremely high AUC
- MLP and Advanced NN perform similarly
- TabNet has slightly wider variance
- LDA is slightly lower but still strong

Main insight:

classical linear models perform nearly as well as deep learning models  
This suggests that the disease signal is strongly represented in the selected gene features.

---

### Figure 9 — Model Comparison (AUC, Alternative View)
<p align="center">
  <img src="Figures/output-23.png" width="550">
</p>


This second comparison plot confirms the same trend:

- all models have high median AUC
- deep learning does not dramatically outperform linear baselines
- variability is larger for complex models

---

## 10.2 Performance by Cell Type

To understand which immune cell groups contribute the most to disease prediction, we computed mean AUC across major cell types.

### Figure 10 — Mean AUC per Cell Type & Model
<p align="center">
  <img src="Figures/output-24.png" width="550">
</p>


Key findings:

- **Monocytes** show the strongest signal (~0.99+)
- **T cells** and **NK cells** are also highly predictive
- **Dendritic cells** perform strongly
- **B cells** and **Cycling cells** show weaker predictive signal

This suggests that the immune response signature in COVID-19 is most prominent in:

myeloid compartments (Monocytes / Dendritic)  
and cytotoxic compartments (T / NK)

---

## 10.3 Performance by Severity Group

We also evaluated performance across severity subgroups.

### Figure 11 — Mean AUC per Severity & Model
<p align="center">
  <img src="Figures/output-25.png" width="550">
</p>


Results show:

- Mild samples are often easiest to separate
- Critical samples remain strongly separable
- Severe cases show slightly lower AUC

This may reflect biological heterogeneity in severe disease, where immune states can vary more widely.

---

Across multiple modeling approaches, the results are consistent:

- Disease vs Healthy is highly predictable from gene expression features.
- Neural networks converge quickly and achieve near-perfect AUC.
- Classical linear models perform almost equally well.
- Monocytes and T/NK compartments carry the strongest disease signal.
- Predictive strength varies slightly across severity groups.

---




---

# Final Summary

This project implemented a full single-cell RNA-seq workflow from raw quality control to clustering, marker-based annotation, and multiple machine learning models for predicting **Disease vs Healthy**.  
The pipeline was structured into 10 phases, each contributing a key component of the final analysis.

---

## Results Summary Table

| Phase | Goal | Main Outputs | Key Takeaway |
|------:|------|--------------|--------------|
| 1 | Data loading & preparation | AnnData object, metadata, initial structure | Dataset is well-formed with disease + severity labels |
| 2 | Quality control (QC) | Violin plots for genes/counts/mito | QC metrics show strong variability and clear outliers |
| 3 | Filtering + normalization | Filtered cells, normalized expression | Removes noisy cells and improves downstream stability |
| 4 | PCA + dimensionality reduction | Variance ratio + PCA projections | Strong structure exists but not fully separated by severity |
| 5 | Neighborhood graph + Leiden tuning | UMAP at multiple resolutions | Resolution affects granularity; stable biological clusters emerge |
| 6 | Final clustering + composition | Final UMAP + cluster fractions | Clusters contain distinct immune populations; disease enrichment differs |
| 7 | Feature engineering for ML | Aggregated gene features per sample | Transforms scRNA-seq into supervised ML-ready format |
| 8 | Neural models (MLP + Advanced NN) | Training curves + ROC | Deep learning performs extremely well (near-perfect AUC) |
| 9 | TabNet training | Training history + ROC | TabNet also achieves strong performance but higher variance |
| 10 | Model comparison + stratified analysis | Boxplots + heatmaps | Linear models perform almost as well; Monocytes & T/NK dominate signal |

---

## Key Biological Findings

Across clustering and marker-based interpretation, the immune landscape reveals meaningful differences between **Healthy** and **COVID-19 Disease**:

### 1) Strong immune cell-type structure
Clustering identifies multiple distinct immune compartments, including:

- T cells (CD4/CD8)
- NK cells
- Monocytes (classical + inflammatory)
- Dendritic cells
- B cells / Plasma-like signatures
- Platelets
- Cycling cells

These populations form well-separated regions in UMAP space, confirming strong biological signal.

---

### 2) Disease signal is strongest in Monocytes and cytotoxic compartments
Model stratification shows the strongest predictive performance for:

- **Monocytes**
- **T cells**
- **NK cells**
- **Dendritic cells**

This suggests that COVID-19 alters immune gene expression most strongly in:

- innate myeloid response
- cytotoxic immune response

---

### 3) Severity is more heterogeneous than disease vs healthy
While disease vs healthy is highly separable, severity classes overlap more:

- Critical and severe states share partially overlapping immune patterns
- Severe samples show higher variability

This aligns with the idea that severe disease can arise from multiple immune trajectories.

---

### 4) Predictive features are highly informative
All models achieved very high AUC, indicating that the selected gene expression signatures contain strong discriminative information for infection status.

---

## Limitations

Although the results are strong, several limitations should be considered:

### 1) Potential donor / batch effects
If the dataset contains donor-specific effects, models may learn:

- patient identity signatures
- technical batch patterns

rather than true disease biology.

---

### 2) Aggregation for ML loses single-cell resolution
Phase 7 required converting scRNA-seq into tabular ML features.  
This aggregation can hide:

- rare cell states
- within-cluster heterogeneity
- subtle severity progression

---

### 3) Possible class imbalance
Some severity groups may contain fewer samples, which can lead to:

- inflated AUC in dominant classes
- less reliable performance in minority groups

---

### 4) Risk of overfitting due to strong signal
Near-perfect AUC suggests strong separation, but also raises the possibility that:

- the dataset may be “too easy”
- leakage could exist (e.g., sample-level bias)

---

## Future Work

Several improvements could strengthen this study and extend its biological impact:

### 1) Perform batch correction
Apply methods such as:

- Harmony
- Scanorama
- scVI

to reduce donor/batch effects before clustering and ML.

---

### 2) Differential expression analysis per cluster
Perform DE testing between:

- Disease vs Healthy within each cluster
- Severity comparisons within key immune types

This will identify mechanistic pathways and marker genes.

---

### 3) Trajectory inference for severity progression
Use tools such as:

- PAGA
- Slingshot
- Monocle

to model immune progression across severity.

---

### 4) Interpretability and biomarker extraction
Extract interpretable gene signatures from:

- Logistic Regression coefficients
- TabNet feature masks
- SHAP values for NN models

to identify robust biomarkers.

---

### 5) External validation
Test the models on an independent scRNA-seq COVID dataset to confirm generalization.

---

# Final Conclusion

This project successfully demonstrates that:

- scRNA-seq immune profiles contain strong disease signatures.
- clustering reveals biologically meaningful immune populations.
- supervised ML models can classify disease state with extremely high accuracy.
- Monocytes and cytotoxic immune cells carry the strongest predictive signal.
- severity prediction is harder due to biological heterogeneity.

---

>>>>>>> 9badccb40f4a04c409fcf3d9aa64e5249a3f2b59
