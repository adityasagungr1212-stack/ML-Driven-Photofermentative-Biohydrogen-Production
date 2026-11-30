# ML-Based Biohydrogen Prediction through Photofermentation

This repository contains the Python script for machine-learning-based prediction of biohydrogen production and the experimental dataset used by the workflow.

## Machine learning models

- Multilayer Perceptron (MLP)
- Random Forest (RF)
- Support Vector Regression (SVR)
- Extreme Gradient Boosting (XGBoost)

## Dataset

The script expects the experimental Excel dataset:

`Data ML-Melanie Hydrogen.xlsx`

The dataset is not included in this ZIP because only the Python code was supplied in this conversation. Upload the raw Excel file to the repository's main page alongside this script.

The variables used by the workflow include species, substrate, concentration, time, OD620, biomass, chlorophyll-a, acetic acid (C2), and biohydrogen production (H2), as implemented in the script.

## Workflow

The supplied script includes data preprocessing, train/validation/test splitting, Bayesian hyperparameter optimization, model training and evaluation, performance visualizations, and SHAP-based model interpretation.

## Requirements

Install the Python packages used by the script:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost scikit-optimize shap joblib openpyxl
```

## How to run

1. Place `Data ML-Melanie Hydrogen.xlsx` in the location expected by the script.
2. Check and update the dataset and output-directory paths in the script for your computer.
3. Run:

```bash
python ML_Biohydrogen_Prediction.py
```

## Reproducibility note

The Python script is provided as supplied. Before running it on another computer, review its file paths and confirm that the required input dataset is available.

## Citation and reuse

If you use this code or dataset, cite the associated publication when available. Confirm the dataset ownership and permissions before redistribution.
