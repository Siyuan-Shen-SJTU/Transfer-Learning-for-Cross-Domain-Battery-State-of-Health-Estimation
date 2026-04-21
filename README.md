# Overview

This repository contains the complete code for cross-domain battery state-of-health (SOH) estimation, including feature extraction from partial cycling curves, aging-stage clustering, baseline model training, proposed model training, relative-distance-based adaptive SOH estimation, and SHAP-based interpretability analysis. The workflow is organized as a sequential pipeline in which the outputs of earlier stages are reused by later stages to support reproducibility and reuse.

The proposed framework combines three main ideas: aging-stage-aware clustering, physics-informed learning, and domain-adversarial transfer learning. Statistical descriptors are extracted from partial voltage-capacity segments, screened by Spearman correlation, clustered to provide degradation-stage priors, and then used in a Transformer-based SOH model with physics-informed regularization and domain-adversarial feature alignment. The repository also includes adaptive model selection based on relative distance and SHAP analysis for interpretability.

# Repository goals

This repository is intended to:

- provide a reproducible implementation of the full SOH estimation pipeline,
- separate feature engineering, clustering, model training, adaptive inference, and interpretability into modular scripts,
- save all key intermediate artifacts such as feature tables, clustering labels, scalers, model weights, predictions, and plots,
- support reuse on new battery datasets with the same Excel-based data organization.

# Environment

The codebase is implemented in Python 3 and primarily depends on the following libraries:

- numpy
- pandas
- matplotlib
- scikit-learn
- torch
- optuna
- joblib
- shap

Different scripts use different subsets of these dependencies depending on the task. The proposed model and SHAP analysis rely on PyTorch, while the baseline reference models mainly use scikit-learn.

A typical installation is:

```bash
pip install numpy pandas matplotlib scikit-learn torch optuna joblib shap openpyxl scipy
```

# Expected data format

The workflow is built around Excel workbooks placed in the same directory as the scripts. Several scripts also use sheets such as dataset, mean, or sheet1, depending on the stage of the pipeline. The feature extraction code is designed to detect voltage columns automatically, identify the SOH column, and process raw cycling curves into extracted interval data and feature tables. Downstream scripts read the processed feature tables and, when needed, the mean sheet containing cluster-wise mean curves.

Most scripts resolve paths relative to the folder that contains the script itself and create their own output folders such as clustering_outputs, RF-model_outputs_optuna, SVR-model_outputs_optuna, MLP-model_outputs_optuna, CNN-model_outputs_optuna, Proposed-Model_outputs, test_results, and shap_results. This relative-path design reduces manual path editing and improves portability across machines.

# Recommended execution order

The recommended workflow is:

1. run the feature extraction script,
2. run the clustering script,
3. train the reference models and the proposed model,
4. run relative-distance-based adaptive SOH estimation,
5. run SHAP-based interpretability analysis.

This order follows the actual dependencies among the scripts: feature tables are required before clustering, cluster labels and processed features are required before training the proposed model, trained models are required before adaptive estimation, and saved models plus preprocessing files are required before SHAP analysis.

# Script descriptions

## 1. Feature extraction

**Script:** `1-Feature extractor.py`

This script processes raw battery cycling data and generates the feature tables used throughout the repository. It reads an Excel workbook, detects voltage columns, identifies the SOH column, interpolates voltage-capacity curves, computes incremental-capacity-related information, extracts statistical descriptors, and exports both interval data and engineered features. It also prepares a Spearman-selected feature table containing SOH-relevant descriptors. Outputs are typically saved into dedicated Excel and image subfolders.

## 2. Clustering

**Script:** `2-Clustering.py`

This script performs PCA-based feature compression and hierarchical clustering on the extracted feature table. It standardizes features, removes constant columns, applies PCA up to a target explained-variance threshold, evaluates clustering metrics, and exports cluster labels, t-SNE visualizations, cluster-feature heatmaps, and curve-level summaries such as mean and medoid curves. These cluster assignments are later used as aging-stage priors in the proposed model.

## 3. Random Forest baseline

**Script:** `3-1-RF-ref.py`

This script trains a Random Forest regression baseline for SOH estimation. It reads the extracted tabular feature set, splits the data into training, validation, and test subsets, standardizes the features, performs hyperparameter search, and saves the best model, best parameters, scalers, and final metrics for comparison.

## 4. Support Vector Regression baseline

**Script:** `3-2-SVR-ref.py`

This script implements the SVR baseline. It follows a similar workflow to the RF script: load tabular features, standardize them, sample target-domain data when needed, run randomized hyperparameter search, and save the final model, scalers, selected parameters, and evaluation metrics.

## 5. Multilayer Perceptron baseline

**Script:** `3-3-MLP-ref.py`

This script trains an MLP-based baseline. It reads the extracted feature table together with the mean-curve information, performs train/validation/test splitting, uses Optuna for hyperparameter optimization, retrains the final model using the selected hyperparameters, and saves checkpoints, scalers, predictions, and final metrics.

## 6. CNN baseline

**Script:** `3-4-CNN-ref.py`

This script implements the CNN baseline model. It uses extracted features and mean-curve-related inputs, performs Optuna-based hyperparameter optimization, retrains the selected model configuration, and saves the trained model, predictions, and evaluation metrics.

## 7. Proposed model

**Script:** `3-5-Proposed Model.py`

This is the core training script for the proposed method. It defines a Transformer-based SOH network with convolutional feature projection and cluster embeddings. The training objective combines supervised SOH regression, physics-informed regularization based on finite-difference derivatives with respect to selected capacity features, and domain-adversarial alignment through a gradient reversal layer and domain classifier. Depending on the current version of the script, Optuna may be enabled or disabled, but in all cases the script is responsible for saving trained weights, selected hyperparameters, scalers, prediction files, and performance plots.

## 8. Relative-distance-based adaptive SOH estimation

**Script:** `4-Relative distance SOH estimation.py`

This script performs adaptive SOH estimation by loading pretrained models and selecting the appropriate one according to the relative distance between the target sample and the source-domain distribution. It uses lower and upper thresholds to choose among multiple model variants and supports few-shot fine-tuning using a small number of target-domain samples. Results are saved in the test_results folder.

## 9. SHAP-based interpretability analysis

**Script:** `5-SHAP.py`

This script provides interpretability analysis using SHAP. It loads pretrained models, reconstructs the adaptive model-selection process, computes SHAP values for sampled target-domain data, and saves both numerical SHAP outputs and plots that describe feature contribution patterns. This stage is intended to explain both global and local behavior of the SOH estimation framework.

# Main workflow

## Step 1: generate features

Run the feature extraction script to obtain processed interval data and feature workbooks.

```bash
python "1-Feature extractor.py"
```

## Step 2: perform clustering

Run the clustering script to assign degradation-stage clusters and export clustering visualizations.

```bash
python "2-Clustering.py"
```

## Step 3: train baseline models

Run any of the baseline scripts as needed:

```bash
python "3-1-RF-ref.py"
python "3-2-SVR-ref.py"
python "3-3-MLP-ref.py"
python "3-4-CNN-ref.py"
```

## Step 4: train the proposed model

Run the proposed model script to train the main transfer-learning framework.

```bash
python "3-5-Proposed Model.py"
```

## Step 5: perform adaptive SOH estimation

Run the relative-distance script to select among trained models and perform adaptive target-domain SOH estimation.

```bash
python "4-Relative distance SOH estimation.py"
```

## Step 6: run SHAP analysis

Run the SHAP script to explain feature contributions.

```bash
python "5-SHAP.py"
```

This staged execution reflects the actual organization of the repository and the saved intermediate artifacts used by downstream scripts.

# Outputs

The repository produces several types of outputs:

- processed interval Excel files and extracted feature tables from the feature-extraction stage,
- clustering labels, metrics, heatmaps, and curve visualizations from the clustering stage,
- trained model checkpoints, best-parameter JSON files, scaler files, prediction CSV files, and metrics workbooks from the model-training stage,
- sampled target-domain results and adaptive prediction outputs from the relative-distance stage,
- SHAP tables and SHAP plots from the interpretability stage.

# Evaluation metrics

Model performance is assessed using standard regression metrics including RMSE, MAE, MAPE, and R2R^2R2. SHAP is used to interpret the contributions of individual input features to prediction outcomes and to reveal the feature basis of the relative-distance-driven adaptive model activation strategy.

# Reproducibility notes

To improve reproducibility:

- keep the required Excel files in the same directory as the scripts unless the script explicitly defines a different path,
- run the scripts in the recommended order,
- retain intermediate files such as scalers_and_map.joblib, clustering outputs, and trained model checkpoints,
- ensure that the same random seeds and software versions are used when exact replication is required.

Most scripts explicitly define random seeds, use saved scalers and mappings, and store intermediate artifacts so that downstream analyses can be repeated without rerunning the entire pipeline from scratch.

# Notes

This repository is designed for research use in cross-domain battery SOH estimation. Depending on the specific version of the proposed model script, some settings such as Optuna search, fixed hyperparameters, output folder names, or target-sheet names may differ. Users should therefore check the user-parameter section at the top of each script before running large experiments.
