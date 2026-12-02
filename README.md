# Overview

This repository contains the complete code for cross-domain battery state-of-health (SOH) estimation, including feature extraction from partial cycling curves, aging-stage clustering, baseline model training, proposed model training, relative-distance-based adaptive SOH estimation, and SHAP-based interpretability analysis. Stages are numbered in workflow order. Each entry can start independently using the workbooks and, for frozen predictions, the model files supplied next to the scripts.

The proposed framework combines aging-stage-aware clustering with a cluster-conditioned degradation penalty and domain-adversarial transfer learning. Statistical descriptors are extracted from partial voltage-capacity segments, screened by Spearman correlation, clustered to provide degradation-stage priors, and then used in a Transformer-based SOH model with a cluster-conditioned degradation penalty and domain-adversarial feature alignment. The repository also includes adaptive model selection based on relative distance and SHAP analysis for interpretability. The extended workflow includes four published-method baselines for comparison on the target-domain battery datasets.

# Repository goals

This repository is intended to

- provide a reproducible implementation of the full SOH estimation pipeline,
- separate feature engineering, clustering, model training, adaptive inference, and interpretability into modular scripts,
- save all key intermediate artifacts such as feature tables, clustering labels, scalers, model weights, predictions, and plots,
- support reuse on new battery datasets with the same Excel-based data organization,
- compare the four additional baselines on the same target samples.

# Environment

The codebase is implemented in Python. The reference CPU inference environment used Python 3.10.11, PyTorch 2.7.1 and scikit-learn 1.6.1. The requirements file lists the tested versions of NumPy, pandas, SciPy, matplotlib, PyTorch, scikit-learn, joblib, Optuna and the workbook libraries.

```bash
python -m pip install -r requirements.txt
```

The four additional baselines use capacity descriptors to estimate SOH. PIKAN uses the bundled efficient-kan spline layers. The papers, code revisions and license notices are documented in `BASELINE_SOURCES.md`. GPU and software versions can affect the numerical results of a new training run. The GPU runs for these four baselines and Model A (B01) used PyTorch 2.11.0 with CUDA 12.8.

# Expected data format

The workflow is built around Excel workbooks placed in the same directory as the scripts. Several scripts also use sheets such as dataset, mean, or sheet1, depending on the stage of the pipeline. The feature extraction code is designed to detect voltage columns automatically, identify the SOH column, and process raw cycling curves into extracted interval data and feature tables. Downstream scripts read the processed feature tables and, when needed, the mean sheet containing cluster-wise mean curves.

The seven input workbooks are

- `All-dataset.xlsx` contains the seven original domain sheets and supplies their sample counts and within-sheet identities.
- `Train-dataset.xlsx` and `Test-dataset.xlsx` contain partial voltage-capacity curves.
- `Train-dataset_features.xlsx` and `Test-dataset_features.xlsx` contain the corresponding descriptors and SOH values.
- `Train-dataset_features_extracted.xlsx` and `Test-dataset_features_extracted.xlsx` supply the selected features and stage-specific tables. The source workbook also contains the cluster-mean curves.

Keep these workbooks in their original row order. The manuscript comparison uses 1,500 of the 3,984 target rows (499 LCO, 500 NFM and 501 NCA). The script sorts samples by measured SOH within each domain before drawing the evaluation subset. It computes model predictions and relative-distance scores from the input curves and descriptors alone. The original RF, SVR, MLP and CNN scripts retain their own evaluation routines.

The inference entry also accepts an optional CSV or XLSX via `--input`. Supply a unique sample_id, a domain, the 14 descriptor columns listed in `soh_inference.py`, and qv_00 to qv_50 for the 51 relative voltage offsets. To evaluate labeled samples, supply a separate `--labels` table with sample_id and observed.

# Recommended execution order

1. Extract the capacity descriptors from the input curves.
2. Cluster the source-domain samples and export the cluster summaries.
3. Run the reference models, including the four additional published-method baselines.
4. Train the proposed model or use the supplied checkpoints for adaptive inference, fine-tuning and plotting.
5. Use SHAP to quantify how each capacity descriptor contributes to the predicted SOH of a target sample.

Stage 4-2 generates both Adaptive panels in one run. Stage 4-3 and stage 5 can each run directly from the workbooks and root model files.

# Script descriptions

## 1. Feature extraction

**Script**  `1-Feature extractor.py`

This script processes raw battery cycling data and generates the feature tables used throughout the repository. It reads an Excel workbook, detects voltage columns, identifies the SOH column, interpolates voltage-capacity curves, computes incremental-capacity-related information, extracts statistical descriptors, and exports both interval data and engineered features. It also prepares a Spearman-selected feature table containing SOH-relevant descriptors. Outputs are typically saved into dedicated Excel and image subfolders.

## 2. Clustering

**Script**  `2-Clustering.py`

This script performs PCA-based feature compression and hierarchical clustering on the extracted feature table. It standardizes features, removes constant columns, applies PCA up to a target explained-variance threshold, evaluates clustering metrics, and exports cluster labels, t-SNE visualizations, cluster-feature heatmaps, and curve-level summaries such as mean and medoid curves. These cluster assignments are later used as aging-stage priors in the proposed model.

## 3-1. Random Forest baseline

**Script**  `3-1-RF-ref.py`

This script trains a Random Forest regression baseline for SOH estimation. It reads the capacity descriptors, splits the data into training, validation, and test subsets, standardizes the features, performs hyperparameter search, and saves the best model, best parameters, scalers, and final metrics for comparison.

## 3-2. Support Vector Regression baseline

**Script**  `3-2-SVR-ref.py`

This script implements the SVR baseline. It standardizes the extracted descriptors, searches for SVR hyperparameters, and saves the fitted model, scalers, parameter settings and evaluation metrics.

## 3-3. MLP baseline

**Script**  `3-3-MLP-ref.py`

This script trains an MLP-based baseline. It reads the extracted feature table together with the mean-curve information, performs train/validation/test splitting, uses Optuna for hyperparameter optimization, retrains the final model using the selected hyperparameters, and saves checkpoints, scalers, predictions, and final metrics.

## 3-4. CNN baseline

**Script**  `3-4-CNN-ref.py`

This script implements the CNN baseline model. It uses extracted features and mean-curve-related inputs, performs Optuna-based hyperparameter optimization, retrains the selected model configuration, and saves the trained model, predictions, and evaluation metrics.

## 3-5. TLLib-DANN baseline

**Script**  `3-5-DANN-ref.py`

DANN uses the 14 capacity descriptors from labeled source samples to learn the SOH regression function. A gradient reversal layer connects the shared representation to a source/target discriminator. The unlabeled target pool participates in domain alignment. The script applies the supplied seed-42 weights to the manuscript target samples and supports training from the Excel workbooks.

## 3-6. DSAN-LMMD baseline

**Script**  `3-6-DSAN-LMMD-ref.py`

This regression adaptation uses local maximum mean discrepancy to align source and target representations by SOH group. Source-label quantiles define ten groups, and target group probabilities weight the alignment loss. The script evaluates the supplied weights on the same 1,500 target samples as DANN.

## 3-7. PIKAN baseline

**Script**  `3-7-PIKAN-ref.py`

PIKAN uses a spline-based Kolmogorov-Arnold network. The regression input combines the 14 capacity descriptors with the normalized curve position within each data sheet. The training objective uses source-domain adjacent-curve pairs and includes degradation-dynamics and monotonicity terms.

## 3-8. PINN4SOH baseline

**Script**  `3-8-PINN4SOH-ref.py`

The PINN4SOH adaptation fits an SOH predictor and a degradation-dynamics network to source-domain data. It uses the same 15 input variables and source adjacent-pair construction as the PIKAN experiment. The script exports target predictions and regression metrics.

## 4-1. Proposed model

**Script**  `4-1-Proposed Model.py`

This is the submission training script for the proposed transfer-learning framework. A convolutional projection, Transformer encoder and cluster embedding feed the SOH regressor. The objective combines supervised regression, a degradation-guided finite-difference penalty on selected capacity features and domain alignment through gradient reversal. The training run exports weights, hyperparameters and prediction files.

The same training entry accepts `--model A` for candidate A (B01). It fits feature scaling, PCA and 12-cluster K-means on 8,498 source training rows, with 945 source validation rows. The final degradation weight is 0.5. The supplied Model A weights are from epoch 1,154. New training runs write their own model files.

## 4-2. Relative-distance SOH estimation and plots

**Script**  `4-2-Relative distance SOH estimation.py`

This entry uses the root A, B and C checkpoints, model settings and feature transforms. Source cluster prototypes come from the mean sheet of the extracted source workbook. The 3,984 unlabeled target curves define the normalization range. The Adaptive estimate uses the prediction from Model A for scores below 0.11, Model B for scores from 0.11 to below 0.33, and Model C for scores of 0.33 or higher. The script compares Models A, B and C individually with Random, Uniform, Soft and Adaptive on identical sample IDs. A single run exports predictions and metrics for both cohorts, the seven-strategy comparison chart and the Adaptive observed-versus-estimated SOH plot.

## 4-3. Target-domain fine-tuning

**Script**  `4-3-Finetune 1pct.py`

This experiment measures how SOH prediction errors change after fine-tuning with a small labeled target set. It uses 15 of the 1,500 target samples (1%) together with 118 labeled source samples. Of these 133 samples, 107 are used for fitting and 26 for validation.

For each of Models A, B and C, the script starts from the supplied weights. The three settings update all parameters (`all`), the input projection or convolution alone (`first`), or the final regression layer alone (`last`). In each setting, the script retains the weights with the lowest validation RMSE. It then applies the same relative-distance rule as in step 4-2 and reports MAE, RMSE, R² and MAPE before and after fine-tuning on the remaining 1,485 target samples.

## 5. SHAP-based interpretability analysis

**Script**  `5-SHAP.py`

For each target sample analyzed, SHAP estimates how much each of the 14 capacity descriptors contributes to its predicted SOH. The script varies the descriptors in paired permutations, using reference samples from the same target domain. It keeps the fitted model and the sample's cluster assignment fixed and exports feature contributions, plots and the prediction reconstruction error.

# Main workflow

## Step 1. Generate features

Run the feature extraction script to obtain processed interval data and feature workbooks.

```bash
python "1-Feature extractor.py"
```

## Step 2. Perform clustering

Run the clustering script to assign degradation-stage clusters and export clustering visualizations.

```bash
python "2-Clustering.py"
```

## Step 3. Train or evaluate baseline models

The original four reference scripts train their estimators. Each additional script evaluates its root Baseline checkpoint when available and trains from Excel when that checkpoint is absent. To request fresh training explicitly, append `--train --seed 42`.

```bash
python "3-1-RF-ref.py"
python "3-2-SVR-ref.py"
python "3-3-MLP-ref.py"
python "3-4-CNN-ref.py"
python "3-5-DANN-ref.py"
python "3-6-DSAN-LMMD-ref.py"
python "3-7-PIKAN-ref.py"
python "3-8-PINN4SOH-ref.py"
```

## Step 4. Train the proposed model

Run either configuration from the same entry. Both modes accept `--smoke-test` for one optimizer step.

```bash
python "4-1-Proposed Model.py"
python "4-1-Proposed Model.py" --model A
```

## Step 5. Run adaptive inference or fine-tuning

Generate both Adaptive panels and their underlying results with one command.

```bash
python "4-2-Relative distance SOH estimation.py"
```

To compare predictions before and after fine-tuning on the same target samples, run the following command.

```bash
python "4-3-Finetune 1pct.py"
```

## Step 6. Run SHAP analysis

```bash
python "5-SHAP.py"
```

# Outputs

The repository produces the following outputs.

- processed interval Excel files and extracted feature tables from the feature-extraction stage,
- clustering labels, metrics, heatmaps, and curve visualizations from the clustering stage,
- trained model checkpoints, best-parameter JSON files, scaler files, prediction CSV files, and metrics workbooks from the model-training stage,
- sample-level predictions and four regression metrics for each additional method in the corresponding subfolder of `results/baselines/`,
- stage 4-2 prediction and metric CSV files for each target cohort under `results/`, with two figures in PNG and PDF formats under `results/figures/`,
- SHAP attribution tables and plots.

# Evaluation metrics

The four reported regression metrics are MAE, RMSE, R² and MAPE. With SOH on a 0–1 scale, multiplying MAE or RMSE by 100 expresses the error in SOH percentage points. MAPE is the average absolute error relative to the observed SOH, reported as a percentage. Overall metrics are calculated across the sample rows in the indicated evaluation cohort.

For the frozen Adaptive model, the 1,500-row cohort gives MAE 0.009675, RMSE 0.011932, R² 0.970387 and MAPE 1.0583%. The comparison bars show the corresponding 0.97 and 1.19 SOH percentage points. The scatter plot shows MAE and RMSE in fractional SOH units.

# Reproducibility notes

All numbered entries read their default inputs from the package root. The shared Python modules are kept beside the scripts. Generated directories hold outputs. A fresh run can start with only the distributed root files. Four separate Baseline weight files reproduce the additional methods, and the Model-A, Model-B and Model-C files reproduce frozen inference, fine-tuning and SHAP. Use the training entries to fit new models.

The April submission used identical weights under the A and B filenames. This release uses B01 for A and the submission weights for B and C. The model assignments for the three score intervals were set after examining target-domain results. For the frozen models, the normalization range is recomputed from the original target curve workbook, including when scoring new samples. Record a new training run's software environment and seed when comparing its results with the supplied weights.

# Notes

This repository is designed for research use in cross-domain battery SOH estimation. The numbered filenames specify the reading order. The command-line help for the new entries gives their available modes. For the original feature, clustering and training scripts, see the parameter settings near the top of each file.
