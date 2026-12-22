# Single-Cell RNA-seq Analysis of COVID-19 PBMCs

An exploratory end-to-end single-cell RNA sequencing (scRNA-seq) workflow, from quality control to cell-level Healthy-versus-Disease classification. Clinical severity is used to define held-out disease pools, not as a four-class prediction target.

Implementation: [bioinformatics-project.ipynb](bioinformatics-project.ipynb), blob `84f1807c79e853cbd6c9b39d1f93ad966bd419d8`. The documentation follows executable code and saved outputs rather than conflicting notebook Markdown. Experiments have not been rerun.

## Phase 1 — Dataset and metadata

[GSE293707](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293707), PBMCs, 72,809 cells × 36,602 genes. The input consists of 10x filtered HDF5 matrices.

| GSM | Clinical pool | Initial cells |
|---|---|---:|
| GSM8888963 | Healthy | 18,881 |
| GSM8888964 | Mild | 28,632 |
| GSM8888965 | Severe | 17,330 |
| GSM8888966 | Critical | 7,966 |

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

PCA variance and projections show overlap across pools. They do not establish whether observed differences originate from biology or technical effects.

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

<p align="center"><img src="Figures/output-22.png" width="550"></p>

Initial AUC comparison: affected by global feature selection and repeated runs of one labeled task.

### Revised four-model comparison

All four models use the same outer split per cell group and held-out severity. LDA uses defaults; Logistic Regression uses `max_iter=2000` and balanced class weights; LinearSVC uses balanced class weights. ResMLP uses an input projection to 128 units, batch normalization, GELU, dropout 0.25, three residual blocks and one output logit. Training uses weighted BCEWithLogitsLoss, AdamW (lr 0.0002, weight decay 0.0001), cosine annealing, gradient clipping 1.0, batch size 256, at most 60 epochs and early stopping patience 12. Internal validation is a stratified 20% cell split; restore the best validation-loss checkpoint.

**Residual leakage:** Both versions load `phase7_EXPLORATORY_significant_DEG.csv`, generated using all cells. The DEG list is selected before the severity loop. No training-fold-only DEG recomputation is implemented, despite a contradictory notebook Markdown statement. The Healthy pool is shared between training and test; global HVG selection, annotation and scaling also use held-out data. Disjoint cell IDs and common model splits improve comparability but do not establish leakage-free evaluation. The output filename `phase8_ALL_models_no_leakage.csv` is misleading.

<p align="center"><img src="Figures/output-23.png" width="550"></p>
<p align="center"><img src="Figures/output-24.png" width="650"></p>
<p align="center"><img src="Figures/output-25.png" width="550"></p>

The saved heatmaps report the largest displayed cell-group AUC for Logistic Regression on Dendritic cells (0.998). ResMLP reaches 0.995 on Monocytes and 0.946 on Cycling. T and NK groups also have high reported AUC. ResMLP mean AUC by held-out pool: Mild 0.978, Severe 0.960, Critical 0.962. These are binary discrimination results, not severity prediction or validated biomarkers.

| Model | Reported mean AUC | Reported mean accuracy |
|---|---:|---:|
| AdvancedNN_ResMLP | 0.966869 | 0.886894 |
| LogReg | 0.962160 | 0.912174 |
| LinearSVM | 0.958106 | 0.909272 |
| LDA | 0.957028 | 0.906846 |

The stored final summary uses arithmetic means grouped by model. Final plotting/summary cells reference `df` without explicitly reloading the revised CSV in that section; a clean re-execution is needed to verify provenance. ResMLP has the highest reported AUC, while Logistic Regression has the highest reported accuracy. No statistical significance or independent donor performance is established.

## Limitations and future work

- Four pooled samples, no donor-resolved validation, and pseudoreplication.
- Full-data DE feature selection, global preprocessing and annotation; shared Healthy pool.
- Cell-level predictions do not establish patient-level diagnosis or four-class severity classification.
- Repeated initial runs and notebook-state-dependent final summaries require clean re-execution.
- Collect multiple independent donors per condition; use donor-grouped outer and inner splits, training-only feature selection and fitted preprocessing, and independent external validation.
- Use donor-by-cell-type pseudobulk for replicated DE when donor-resolved counts are available. Evaluate batch correction cautiously; severity and pool are confounded.
- Explore elastic-net logistic regression and candidate gene signatures; validate any interpretation independently. Cross-sectional severity categories do not establish temporal trajectories.

## Conclusion

The project demonstrates an exploratory scRNA-seq pipeline and cell-level binary modeling. Linear models were competitive with deeper models in the reported experiments. The results are potentially optimistic and do not establish leakage-free prediction, independent donor generalization, validated biomarkers or causal biological mechanisms.
