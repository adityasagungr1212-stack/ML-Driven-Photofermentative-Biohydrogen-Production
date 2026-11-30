# ============================================================
# ML-MILNI - H2 PREDICTION
# ============================================================
#
# Models:
#   1. MLP
#   2. Random Forest
#   3. SVR
#   4. XGBoost
#
# Dataset:
#   Data ML-Melanie Hydrogen.xlsx
#
# Target:
#   H2 (μmol/ mg biomass)
#
# Numerical Features:
#   1. Concentration (mM)
#   2. Time (h)
#   3. OD620
#   4. Biomass (mg/L)
#   5. Chl-a (mg/L)
#   6. Acetic acid VFA (C2) (mg/L)
#
# Categorical Features:
#   Species (One-Hot Encoding)
#   Substrate (One-Hot Encoding)
#   Substrate (One-Hot Encoding)
#
# Data split: 70% Training / 15% Validation / 15% Testing
# Hyperparameter optimization: BayesSearchCV, 20 iterations, 3-fold CV
# Figures: TIFF, 600 DPI, 6 x 6 inch
#
# NOTE:
# The original output directory, subdirectories, model names,
# model colors, and output filenames are retained.
# ============================================================

# ============================================================
# PART 1 - IMPORT LIBRARIES
# ============================================================

import os
import time
import random
import warnings

os.environ["PYTHONHASHSEED"] = "1"

import numpy as np
np.random.seed(1)
random.seed(1)

warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical
import shap


# ============================================================
# PART 2 - GLOBAL SETTINGS
# ============================================================

RANDOM_STATE = 1

DATA_FILE = (
    r"e:\Document 2025\Yuan Ze University Taiwan S2"
    r"\Prepare publication\Paper Milni (2nd Author)"
    r"\Data ML-Melanie Hydrogen.xlsx"
)

TARGET = "H2 (μmol/ mg biomass)"

FEATURES = [
    "Concentration (mM)",
    "Time (h)",
    "OD620",
    "Biomass (mg/L)",
    "Chl-a (mg/L)",
    "Acetic acid VFA (C2) (mg/L)"
]

CATEGORICAL_FEATURES = ["Species", "Substrate"]
ALL_FEATURES = FEATURES + CATEGORICAL_FEATURES

OUTPUT_DIR = (
    r"e:\Document 2025\Yuan Ze University Taiwan S2"
    r"\Prepare publication\Paper Milni (2nd Author)"
    r"\MILNI_Results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SUBDIRS = [
    "Prediction_Plots",
    "Residual_Plots",
    "Learning_Curves",
    "Taylor_Diagram",
    "Plots",
    "SHAP"
]

for subdir in SUBDIRS:
    os.makedirs(os.path.join(OUTPUT_DIR, subdir), exist_ok=True)


# ============================================================
# PART 3 - MODEL COLORS & MARKERS
# ============================================================

model_styles = {
    "MLP": {"color": "#1f77b4", "marker": "o"},
    "Random Forest": {"color": "#2ca02c", "marker": "s"},
    "SVR": {"color": "#ff7f0e", "marker": "^"},
    "XGBoost": {"color": "#9467bd", "marker": "D"}
}


# ============================================================
# PART 4 - CUSTOM MLP ESTIMATOR
# ============================================================

class MILNI_MLP(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        hidden_units=64,
        activation="relu",
        alpha=0.0001,
        learning_rate_init=0.001,
        max_iter=3000,
        random_state=1
    ):
        self.hidden_units = hidden_units
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = MLPRegressor(
            hidden_layer_sizes=(int(self.hidden_units),),
            activation=self.activation,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=self.random_state
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# ============================================================
# PART 5 - LOAD DATA
# ============================================================

print("\n")
print("=" * 70)
print("ML-MILNI - H2 PREDICTION")
print("=" * 70)
print("\nLoading dataset...")

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"\nFile tidak ditemukan:\n{DATA_FILE}")

data = pd.read_excel(DATA_FILE)

print("\nDataset information")
print("-" * 70)
print(f"Dataset shape       : {data.shape}")
print(f"Number observations : {len(data)}")


# ============================================================
# PART 6 - CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ALL_FEATURES + [TARGET]
missing_columns = [col for col in required_columns if col not in data.columns]

if missing_columns:
    raise ValueError(
        "\nKolom berikut tidak ditemukan:\n" + "\n".join(missing_columns)
    )


# ============================================================
# PART 7 - SELECT DATA
# ============================================================

df = data[required_columns].copy()


# ============================================================
# PART 8 - CONVERT NUMERIC FEATURES; KEEP SPECIES AND SUBSTRATE CATEGORICAL
# ============================================================

for col in FEATURES + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

for col in CATEGORICAL_FEATURES:
    df[col] = df[col].astype("string").str.strip()
    df[col] = df[col].replace("", pd.NA)


# ============================================================
# PART 9 - MISSING VALUES
# ============================================================

print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna().reset_index(drop=True)
print(f"\nDataset after cleaning: {df.shape}")


# ============================================================
# PART 10 - DEFINE X AND Y
# ============================================================

X = df[ALL_FEATURES].copy()
y = df[TARGET].copy()

print("\nNumerical input features:")
for i, feature in enumerate(FEATURES, start=1):
    print(f"{i}. {feature}")

print("\nCategorical input features:")
for feature in CATEGORICAL_FEATURES:
    print(f"- {feature} (One-Hot Encoding)")

print(f"\nTarget: {TARGET}")


# ============================================================
# PART 11 - DATA SPLITTING
# ============================================================

# 70% TRAIN / 15% VALIDATION / 15% TEST
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE, shuffle=True
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.1765,
    random_state=RANDOM_STATE, shuffle=True
)

print("\n")
print("=" * 70)
print("DATA SPLITTING")
print("=" * 70)
print(f"Training set   : {len(X_train)} observations")
print(f"Validation set : {len(X_val)} observations")
print(f"Testing set    : {len(X_test)} observations")
print(f"Total          : {len(X_train) + len(X_val) + len(X_test)}")


# ============================================================
# PART 12 - PREPROCESSORS
# ============================================================
# Numerical features are scaled for MLP/SVR, as in the original
# workflow. Tree models retain unscaled numerical features.
# Species and Substrate are One-Hot Encoded for all four models.

try:
    onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:  # compatibility with older scikit-learn
    onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

def make_preprocessor(scale_numeric):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), FEATURES),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", onehot_encoder)
                ]),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


# Create a fresh encoder per preprocessor to avoid shared fitted state.
def build_preprocessor(scale_numeric):
    try:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        enc = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), FEATURES),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", enc)
                ]),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


# ============================================================
# PART 13 - MACHINE LEARNING MODELS
# ============================================================

models = {
    "MLP": Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("regressor", MILNI_MLP(random_state=RANDOM_STATE, max_iter=3000))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("regressor", RandomForestRegressor(
            random_state=RANDOM_STATE, n_jobs=-1
        ))
    ]),

    "SVR": Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("regressor", SVR())
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("regressor", XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0
        ))
    ])
}


# ============================================================
# PART 14 - BAYESIAN SEARCH SPACES
# ============================================================

param_spaces = {
    "MLP": {
        "regressor__hidden_units": Integer(16, 256),
        "regressor__activation": Categorical(["relu", "tanh"]),
        "regressor__alpha": Real(1e-6, 1e-2, prior="log-uniform"),
        "regressor__learning_rate_init": Real(1e-4, 1e-2, prior="log-uniform")
    },

    "Random Forest": {
        "regressor__n_estimators": Integer(100, 500),
        "regressor__max_depth": Integer(2, 20),
        "regressor__min_samples_split": Integer(2, 10),
        "regressor__min_samples_leaf": Integer(1, 5),
        "regressor__max_features": Categorical(["sqrt", "log2", 1.0])
    },

    "SVR": {
        "regressor__C": Real(0.1, 100, prior="log-uniform"),
        "regressor__epsilon": Real(0.001, 1, prior="log-uniform"),
        "regressor__gamma": Real(1e-4, 1, prior="log-uniform"),
        "regressor__kernel": Categorical(["rbf", "linear"])
    },

    "XGBoost": {
        "regressor__n_estimators": Integer(100, 500),
        "regressor__max_depth": Integer(2, 10),
        "regressor__learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "regressor__subsample": Real(0.6, 1.0),
        "regressor__colsample_bytree": Real(0.6, 1.0),
        "regressor__min_child_weight": Integer(1, 10),
        "regressor__reg_lambda": Real(0.1, 10, prior="log-uniform")
    }
}


# ============================================================
# PART 15 - METRIC FUNCTION
# ============================================================

def calculate_metrics(y_true, y_pred, n_features):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    n = len(y_true)
    if n - n_features - 1 > 0:
        r2_adj = 1 - ((1 - r2) * (n - 1) / (n - n_features - 1))
    else:
        r2_adj = np.nan

    if mse > 0:
        k = n_features + 1
        aic = n * np.log(mse) + 2 * k
        bic = n * np.log(mse) + k * np.log(n)
    else:
        aic = np.nan
        bic = np.nan

    return {
        "R2": r2,
        "Adjusted_R2": r2_adj,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "AIC": aic,
        "BIC": bic
    }


# ============================================================
# PART 16 - BAYESIAN OPTIMIZATION AND MODEL EVALUATION
# ============================================================

results = []
best_models = {}
best_params = {}
tuning_summary = {}
predictions = {}
transformed_feature_names = {}

for name in models:
    print("\n")
    print("=" * 70)
    print(f"TRAINING & BAYESIAN OPTIMIZATION: {name}")
    print("=" * 70)

    optimizer = BayesSearchCV(
        estimator=models[name],
        search_spaces=param_spaces[name],
        n_iter=20,
        scoring="neg_mean_squared_error",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=True
    )

    start_time = time.perf_counter()
    optimizer.fit(X_train, y_train)
    elapsed_time = time.perf_counter() - start_time

    best_models[name] = optimizer.best_estimator_
    best_params[name] = optimizer.best_params_

    fitted_preprocessor = best_models[name].named_steps["preprocessor"]
    try:
        transformed_feature_names[name] = list(
            fitted_preprocessor.get_feature_names_out()
        )
    except Exception:
        fitted_encoder = (
            best_models[name]
            .named_steps["preprocessor"]
            .named_transformers_["cat"]
            .named_steps["onehot"]
        )
        transformed_feature_names[name] = FEATURES + [
            f"{column}_{category}"
            for column, categories in zip(CATEGORICAL_FEATURES, fitted_encoder.categories_)
            for category in categories
        ]

    tuning_summary[name] = {
        "CV_Folds": 3,
        "Bayesian_Iterations": 20,
        "Total_Fits": 60,
        "Optimization_Time_s": elapsed_time,
        "Best_CV_Score": optimizer.best_score_
    }

    pred_train = best_models[name].predict(X_train)
    pred_val = best_models[name].predict(X_val)
    pred_test = best_models[name].predict(X_test)

    predictions[name] = {
        "train": pred_train,
        "validation": pred_val,
        "test": pred_test
    }

    # Number of encoded input features for adjusted R2/AIC/BIC.
    n_encoded_features = len(transformed_feature_names[name])

    train_metrics = calculate_metrics(y_train, pred_train, n_encoded_features)
    val_metrics = calculate_metrics(y_val, pred_val, n_encoded_features)
    test_metrics = calculate_metrics(y_test, pred_test, n_encoded_features)

    results.append({
        "Model": name,
        "Train_R2": train_metrics["R2"],
        "Train_Adjusted_R2": train_metrics["Adjusted_R2"],
        "Train_MAE": train_metrics["MAE"],
        "Train_MSE": train_metrics["MSE"],
        "Train_RMSE": train_metrics["RMSE"],
        "Validation_R2": val_metrics["R2"],
        "Validation_Adjusted_R2": val_metrics["Adjusted_R2"],
        "Validation_MAE": val_metrics["MAE"],
        "Validation_MSE": val_metrics["MSE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Test_R2": test_metrics["R2"],
        "Test_Adjusted_R2": test_metrics["Adjusted_R2"],
        "Test_MAE": test_metrics["MAE"],
        "Test_MSE": test_metrics["MSE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_AIC": test_metrics["AIC"],
        "Test_BIC": test_metrics["BIC"],
        "Optimization_Time_s": elapsed_time
    })

    print(f"\nBest CV score: {optimizer.best_score_:.6f}")
    print(f"Optimization time: {elapsed_time:.2f} s")
    print("\nBest parameters:")
    for key, value in optimizer.best_params_.items():
        print(f"  {key} = {value}")

    print("\nPerformance:")
    print(f"Train      → R²={train_metrics['R2']:.4f}, RMSE={train_metrics['RMSE']:.4f}")
    print(f"Validation → R²={val_metrics['R2']:.4f}, RMSE={val_metrics['RMSE']:.4f}")
    print(f"Test       → R²={test_metrics['R2']:.4f}, RMSE={test_metrics['RMSE']:.4f}")


# ============================================================
# PART 17 - RESULTS DATAFRAME AND RANKING
# ============================================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("Test_RMSE").reset_index(drop=True)
results_df["Rank"] = np.arange(1, len(results_df) + 1)

best_model_name = results_df.iloc[0]["Model"]
best_model_final = best_models[best_model_name]

print("\n")
print("=" * 70)
print("FINAL MODEL RANKING")
print("=" * 70)
print(results_df[
    ["Rank", "Model", "Train_R2", "Validation_R2", "Test_R2", "Test_RMSE", "Test_MAE"]
].to_string(index=False))
print(f"\nBest model: {best_model_name}")


# ============================================================
# PART 18 - EXPORT EXCEL
# ============================================================

output_excel = os.path.join(OUTPUT_DIR, "ML-Result.xlsx")
print(f"\nSaving Excel results to:\n{output_excel}")

with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    pd.DataFrame(best_params).T.to_excel(writer, sheet_name="Best_Parameters")
    pd.DataFrame(tuning_summary).T.to_excel(writer, sheet_name="Tuning_Summary")

    for name in models:
        pred_df = pd.DataFrame({
            "Experimental_H2": y_test.values,
            "Predicted_H2": predictions[name]["test"]
        })
        pred_df["Residual"] = pred_df["Experimental_H2"] - pred_df["Predicted_H2"]
        pred_df["Absolute_Error"] = np.abs(pred_df["Residual"])
        pred_df["Relative_Error_%"] = np.where(
            pred_df["Experimental_H2"] != 0,
            pred_df["Absolute_Error"] / np.abs(pred_df["Experimental_H2"]) * 100,
            np.nan
        )
        pred_df.to_excel(writer, sheet_name=f"Pred_{name}", index=False)

print("Excel export completed.")


# ============================================================
# PART 19 - ACTUAL VS PREDICTED
# ============================================================

def plot_true_vs_pred(y_true, y_pred, model_name):
    style = model_styles[model_name]
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_true - y_pred

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    x_min = min(y_true.min(), y_pred.min())
    x_max = max(y_true.max(), y_pred.max())
    padding = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
    x_min -= padding
    x_max += padding

    fig, ax = plt.subplots(figsize=(6, 6), dpi=170)
    ax.scatter(
        y_true, y_true, marker="o", facecolors="white",
        edgecolors="black", s=38, alpha=0.75, linewidth=0.8,
        label="Experimental"
    )
    ax.scatter(
        y_true, y_pred, marker=style["marker"], color=style["color"],
        s=70, edgecolor="black", linewidth=0.6, alpha=0.85,
        label=f"Predicted ({model_name})"
    )
    ax.plot([x_min, x_max], [x_min, x_max], "k--", linewidth=1.2, label="y = x")

    slope, intercept = np.polyfit(y_true, y_pred, 1)
    x_line = np.array([x_min, x_max])
    reg_line = slope * x_line + intercept
    ax.plot(x_line, reg_line, color=style["color"], linewidth=1.8, label="Regression")

    std_res = np.std(residuals, ddof=1) if len(residuals) > 1 else 0
    ax.plot(x_line, reg_line + 1.96 * std_res, color="gray", linestyle=":", linewidth=1.0)
    ax.plot(
        x_line, reg_line - 1.96 * std_res, color="gray",
        linestyle=":", linewidth=1.0, label="95% residual band"
    )

    ax.text(
        0.97, 0.03,
        f"R² = {r2:.4f}\nMAE = {mae:.4f}\nMSE = {mse:.4f}\nRMSE = {rmse:.4f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.85)
    )
    ax.set_xlabel("Experimental H₂ (μmol/mg biomass)", fontsize=11)
    ax.set_ylabel("Predicted H₂ (μmol/mg biomass)", fontsize=11)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_title(f"{model_name} - H₂ Prediction", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "Prediction_Plots", f"{model_name}_H2_Prediction.tif"),
        dpi=600, bbox_inches="tight"
    )
    plt.show()
    plt.close()


for name in models:
    plot_true_vs_pred(y_test.values, predictions[name]["test"], name)


# ============================================================
# PART 20 - COMBINED MODEL PREDICTION
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6), dpi=170)
ax.scatter(
    y_test, y_test, facecolors="white", edgecolors="black",
    marker="o", s=40, alpha=0.7, label="Experimental"
)

for name in models:
    style = model_styles[name]
    ax.scatter(
        y_test, predictions[name]["test"], color=style["color"],
        marker=style["marker"], s=65, alpha=0.75,
        edgecolor="black", linewidth=0.5, label=name
    )

all_values = np.concatenate([y_test.values] + [predictions[name]["test"] for name in models])
x_min, x_max = all_values.min(), all_values.max()
padding = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
x_min -= padding
x_max += padding
ax.plot([x_min, x_max], [x_min, x_max], "k--", linewidth=1.3, label="y = x")
ax.set_xlabel("Experimental H₂ (μmol/mg biomass)", fontsize=11)
ax.set_ylabel("Predicted H₂ (μmol/mg biomass)", fontsize=11)
ax.set_title("Experimental vs Predicted H₂", fontsize=12, fontweight="bold")
ax.legend(fontsize=8, frameon=False)
ax.grid(True, linestyle=":", alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "Prediction_Plots", "All_Models_H2_Comparison.tif"),
    dpi=600, bbox_inches="tight"
)
plt.show()
plt.close()


# ============================================================
# PART 21 - RESIDUAL DISTRIBUTION
# ============================================================

for name in models:
    style = model_styles[name]
    residuals = y_test.values - predictions[name]["test"]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=170)
    sns.histplot(residuals, kde=True, ax=ax, color=style["color"], alpha=0.45, edgecolor="black")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.5, label="Zero error")
    ax.set_xlabel("Residual (Experimental − Predicted)", fontsize=11)
    ax.set_ylabel("Count / Density", fontsize=11)
    ax.set_title(f"Residual Distribution - {name}", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "Residual_Plots", f"{name}_H2_Residual.tif"),
        dpi=600, bbox_inches="tight"
    )
    plt.show()
    plt.close()


# ============================================================
# PART 22 - COMBINED RESIDUAL DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6), dpi=170)
for name in models:
    residuals = y_test.values - predictions[name]["test"]
    sns.kdeplot(
        residuals, ax=ax, color=model_styles[name]["color"],
        linewidth=2, label=name
    )
ax.axvline(0, color="black", linestyle="--", linewidth=1.3)
ax.set_xlabel("Residual (Experimental − Predicted)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("Residual Density Comparison", fontsize=12, fontweight="bold")
ax.legend(frameon=False)
ax.grid(True, linestyle=":", alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "Residual_Plots", "All_Models_Residual_Density.tif"),
    dpi=600, bbox_inches="tight"
)
plt.show()
plt.close()


# ============================================================
# PART 23 - LEARNING CURVES
# ============================================================

for name in models:
    print(f"\nGenerating learning curve: {name}")
    model = best_models[name]

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train, cv=3,
        scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
    )

    train_rmse = -np.mean(train_scores, axis=1)
    val_rmse = -np.mean(val_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    style = model_styles[name]

    plt.figure(figsize=(6, 6), dpi=170)
    plt.plot(
        train_sizes, train_rmse, marker="o", color=style["color"],
        linestyle="-", linewidth=2, markersize=6, markeredgewidth=1,
        label="Training RMSE"
    )
    plt.plot(
        train_sizes, val_rmse, marker="^", color="#444444",
        linestyle="-", linewidth=2, markersize=6, markeredgewidth=1,
        label="Cross-validation RMSE"
    )
    plt.fill_between(
        train_sizes, train_rmse - train_std, train_rmse + train_std,
        color=style["color"], alpha=0.10
    )
    plt.fill_between(
        train_sizes, val_rmse - val_std, val_rmse + val_std,
        color="#444444", alpha=0.08
    )
    plt.xlabel("Training Set Size", fontsize=11)
    plt.ylabel("RMSE", fontsize=11)
    plt.title(f"Learning Curve - {name}", fontsize=12, fontweight="bold")
    plt.legend(frameon=False, fontsize=9, loc="best")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "Learning_Curves", f"{name}_LearningCurve.tif"),
        dpi=600, bbox_inches="tight"
    )
    plt.show()
    plt.close()


# ============================================================
# PART 24 - TAYLOR DIAGRAM
# ============================================================

obs = y_test.values
ref_std = np.std(obs, ddof=1)

fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"projection": "polar"}, dpi=170)
ax.set_thetamin(0)
ax.set_thetamax(90)
ax.scatter(0, ref_std, marker="*", color="black", s=180, edgecolor="black",
           zorder=10, label="Experimental")

for name in models:
    pred = predictions[name]["test"]
    std_val = np.std(pred, ddof=1)
    corr_val = np.corrcoef(obs, pred)[0, 1]
    corr_val = np.clip(corr_val, 0, 1)
    angle = np.arccos(corr_val)
    style = model_styles[name]
    ax.scatter(angle, std_val, marker=style["marker"], color=style["color"],
               s=100, edgecolor="black", linewidth=0.7, zorder=5, label=name)

corr_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
ax.set_xticks(np.arccos(np.array(corr_ticks)))
ax.set_xticklabels([f"{c:.2f}" for c in corr_ticks])
ax.set_ylabel("Standard deviation", labelpad=35)
ax.set_title("Taylor Diagram - H₂ Prediction", fontsize=12, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), frameon=False, fontsize=8)
ax.grid(True)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "Taylor_Diagram", "Taylor_Diagram_H2.tif"),
    dpi=600, bbox_inches="tight"
)
plt.show()
plt.close()


# ============================================================
# PART 25 - MODEL COMPARISON
# ============================================================

comparison_metrics = {
    "Test_RMSE": "RMSE Comparison",
    "Test_MAE": "MAE Comparison",
    "Test_MSE": "MSE Comparison",
    "Test_R2": "R² Comparison",
    "Test_Adjusted_R2": "Adjusted R² Comparison",
    "Test_AIC": "AIC Comparison",
    "Test_BIC": "BIC Comparison"
}

for metric, title in comparison_metrics.items():
    plt.figure(figsize=(6, 6), dpi=170)
    colors = [model_styles[model]["color"] for model in results_df["Model"]]
    bars = plt.bar(
        results_df["Model"], results_df[metric],
        color=colors, edgecolor="black", linewidth=0.7
    )
    plt.title(title, fontsize=12, fontweight="bold")
    plt.ylabel(metric, fontsize=11)
    plt.xticks(rotation=30)
    plt.grid(axis="y", linestyle=":", alpha=0.3)

    for bar, value in zip(bars, results_df[metric]):
        if pd.notna(value):
            offset = abs(value) * 0.01 if value != 0 else 0.01
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{value:.3f}", ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "Plots", f"{metric}_Comparison.tif"),
        dpi=600, bbox_inches="tight"
    )
    plt.show()
    plt.close()


# ============================================================
# PART 26 - FEATURE IMPORTANCE
# ============================================================
# Importance is calculated on the transformed feature matrix,
# so individual One-Hot encoded Species and Substrate levels are included.

importance_results = []

for name in models:
    print(f"\nCalculating feature importance: {name}")
    model = best_models[name]
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    X_val_transformed = preprocessor.transform(X_val)
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(regressor, "feature_importances_"):
        importance = regressor.feature_importances_
        importance_method = "Native feature importance"
    else:
        perm = permutation_importance(
            model, X_val, y_val, n_repeats=10,
            random_state=RANDOM_STATE, scoring="r2", n_jobs=-1
        )
        # Permutation importance operates on the original input columns.
        importance = perm.importances_mean
        feature_names = ALL_FEATURES
        importance_method = "Permutation importance"

    fi = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    fi = fi.sort_values("Importance", ascending=False).reset_index(drop=True)
    fi["Rank"] = np.arange(1, len(fi) + 1)
    fi["Method"] = importance_method
    importance_results.append({"Model": name, "Importance": fi})

    top_fi = fi.head(10).sort_values("Importance")
    plt.figure(figsize=(6, 6), dpi=170)
    plt.barh(
        top_fi["Feature"], top_fi["Importance"],
        color=model_styles[name]["color"], edgecolor="black"
    )
    plt.xlabel("Importance", fontsize=11)
    plt.ylabel("Feature", fontsize=11)
    plt.title(f"Feature Importance - {name}", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle=":", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "Plots", f"FeatureImportance_{name}.tif"),
        dpi=600, bbox_inches="tight"
    )
    plt.show()
    plt.close()


# ============================================================
# PART 27 - EXPORT FEATURE IMPORTANCE
# ============================================================

feature_importance_excel = os.path.join(OUTPUT_DIR, "Feature_Importance.xlsx")

with pd.ExcelWriter(feature_importance_excel, engine="openpyxl") as writer:
    for item in importance_results:
        sheet_name = item["Model"].replace(" ", "_")
        item["Importance"].to_excel(writer, sheet_name=sheet_name, index=False)

print(f"\nFeature importance saved to:\n{feature_importance_excel}")


# ============================================================
# PART 28 - CORRELATION HEATMAP
# ============================================================
# Include numerical inputs, One-Hot Encoded Species/Substrate, and target.
# Categorical columns are encoded only for this correlation visualization;
# the model pipelines still perform their own One-Hot Encoding.

heatmap_features = pd.get_dummies(
    df[ALL_FEATURES].copy(),
    columns=CATEGORICAL_FEATURES,
    dtype=int
)
corr_data = pd.concat(
    [heatmap_features.reset_index(drop=True),
     df[[TARGET]].reset_index(drop=True)],
    axis=1
).corr(numeric_only=True)

# Wider figure accommodates the additional One-Hot Encoded categories.
heatmap_size = max(9, min(18, 0.55 * len(corr_data.columns)))
plt.figure(figsize=(heatmap_size, heatmap_size), dpi=170)
sns.heatmap(
    corr_data, annot=True, fmt=".2f", cmap="RdBu_r",
    square=True, linewidths=0.5, center=0, annot_kws={"size": 7}
)
plt.title("Correlation Matrix", fontsize=12, fontweight="bold")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "Plots", "Correlation_Heatmap.tif"),
    dpi=600, bbox_inches="tight"
)
plt.show()
plt.close()



# ============================================================
# PART 29 - SHAP ANALYSIS
# ============================================================

print("\n")
print("=" * 70)
print("SHAP MODEL INTERPRETATION")
print("=" * 70)

SHAP_DIR = os.path.join(OUTPUT_DIR, "SHAP")
os.makedirs(SHAP_DIR, exist_ok=True)

SHAP_BACKGROUND_SIZE = 50
SHAP_TEST_SIZE = 100
KERNEL_SHAP_NSAMPLES = 100

# Use the same test observations for all models
n_shap_test = min(SHAP_TEST_SIZE, len(X_test))
X_shap_raw = X_test.iloc[:n_shap_test].copy()

shap_summary_results = []

# SHAP models
shap_models = ["SVR", "Random Forest", "XGBoost"]

for model_name in shap_models:

    print(f"\nCalculating SHAP: {model_name}")

    pipeline = best_models[model_name]

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    # Transform data
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_shap_raw)

    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(X_train_transformed, "toarray"):
        X_train_transformed = X_train_transformed.toarray()

    if hasattr(X_test_transformed, "toarray"):
        X_test_transformed = X_test_transformed.toarray()

    X_train_transformed = np.asarray(X_train_transformed)
    X_test_transformed = np.asarray(X_test_transformed)

    try:

        # ----------------------------------------------------
        # SVR: KernelSHAP
        # ----------------------------------------------------
        if model_name == "SVR":

            background = shap.sample(
                X_train_transformed,
                min(
                    SHAP_BACKGROUND_SIZE,
                    len(X_train_transformed)
                ),
                random_state=RANDOM_STATE
            )

            explainer = shap.KernelExplainer(
                regressor.predict,
                background
            )

            shap_values = explainer.shap_values(
                X_test_transformed,
                nsamples=KERNEL_SHAP_NSAMPLES
            )

        # ----------------------------------------------------
        # RANDOM FOREST AND XGBOOST: TreeSHAP
        # ----------------------------------------------------
        else:

            explainer = shap.TreeExplainer(regressor)

            shap_values = explainer.shap_values(
                X_test_transformed
            )

        # ----------------------------------------------------
        # FORMAT SHAP VALUES
        # ----------------------------------------------------
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = np.asarray(shap_values)
        shap_values = np.squeeze(shap_values)

        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        if shap_values.shape[1] != len(feature_names):
            raise ValueError(
                "Mismatch between SHAP values and feature names."
            )

        # ----------------------------------------------------
        # EXPORT SHAP VALUES
        # ----------------------------------------------------
        shap_df = pd.DataFrame(
            shap_values,
            columns=feature_names
        )

        shap_df.insert(
            0,
            "Test_observation",
            X_shap_raw.index.to_numpy()
        )

        shap_df.to_excel(
            os.path.join(
                SHAP_DIR,
                f"SHAP_Values_{model_name.replace(' ', '_')}.xlsx"
            ),
            index=False
        )

        # ----------------------------------------------------
        # GLOBAL SHAP IMPORTANCE
        # ----------------------------------------------------
        mean_abs_shap = np.mean(
            np.abs(shap_values),
            axis=0
        )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Mean_abs_SHAP": mean_abs_shap
        }).sort_values(
            "Mean_abs_SHAP",
            ascending=False
        ).reset_index(drop=True)

        importance_df.insert(
            0,
            "Rank",
            np.arange(1, len(importance_df) + 1)
        )

        importance_df.insert(
            0,
            "Model",
            model_name
        )

        shap_summary_results.append(importance_df)

        # ----------------------------------------------------
        # SHAP SUMMARY PLOT
        # ----------------------------------------------------
        shap.summary_plot(
            shap_values,
            X_test_transformed,
            feature_names=feature_names,
            max_display=20,
            show=False
        )

        plt.title(f"SHAP Summary - {model_name}")
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SHAP_DIR,
                f"SHAP_Summary_{model_name.replace(' ', '_')}.tif"
            ),
            dpi=600,
            bbox_inches="tight"
        )

        plt.close()

        # ----------------------------------------------------
        # SHAP BAR PLOT
        # ----------------------------------------------------
        shap.summary_plot(
            shap_values,
            X_test_transformed,
            feature_names=feature_names,
            plot_type="bar",
            max_display=20,
            show=False
        )

        plt.title(f"SHAP Importance - {model_name}")
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SHAP_DIR,
                f"SHAP_Bar_{model_name.replace(' ', '_')}.tif"
            ),
            dpi=600,
            bbox_inches="tight"
        )

        plt.close()

        # ----------------------------------------------------
        # SHAP DEPENDENCE PLOT
        # ----------------------------------------------------
        top_feature_index = int(
            np.argmax(mean_abs_shap)
        )

        shap.dependence_plot(
            top_feature_index,
            shap_values,
            X_test_transformed,
            feature_names=feature_names,
            show=False
        )

        plt.title(f"SHAP Dependence - {model_name}")
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SHAP_DIR,
                f"SHAP_Dependence_{model_name.replace(' ', '_')}.tif"
            ),
            dpi=600,
            bbox_inches="tight"
        )

        plt.close()

        print(f"SHAP completed: {model_name}")
        print(
            "Top feature:",
            feature_names[top_feature_index]
        )

    except Exception as error:

        print(f"SHAP failed for {model_name}: {error}")


# ------------------------------------------------------------
# EXPORT COMBINED SHAP IMPORTANCE
# ------------------------------------------------------------
if shap_summary_results:

    combined_shap = pd.concat(
        shap_summary_results,
        ignore_index=True
    )

    combined_shap.to_excel(
        os.path.join(
            SHAP_DIR,
            "SHAP_Global_Importance_All_Models.xlsx"
        ),
        index=False
    )

print("\nSHAP analysis completed.")
print(f"Results saved in: {SHAP_DIR}")



# ============================================================
# PART 30 - OVERFITTING DIAGNOSIS
# ============================================================

print("\n")
print("=" * 70)
print("OVERFITTING DIAGNOSIS")
print("=" * 70)

for name in models:
    row = results_df[results_df["Model"] == name].iloc[0]
    train_r2 = row["Train_R2"]
    test_r2 = row["Test_R2"]
    train_rmse = row["Train_RMSE"]
    test_rmse = row["Test_RMSE"]
    gap = train_r2 - test_r2

    print(f"\n{name}")
    print(f"Training R²  : {train_r2:.4f}")
    print(f"Testing R²   : {test_r2:.4f}")
    print(f"Training RMSE: {train_rmse:.4f}")
    print(f"Testing RMSE : {test_rmse:.4f}")
    print(f"R² gap       : {gap:.4f}")

    if gap > 0.15 and train_r2 > 0.95:
        print("STATUS: Possible overfitting")
    elif train_r2 < 0.60 and test_r2 < 0.60:
        print("STATUS: Possible underfitting")
    else:
        print("STATUS: Good generalization")


# ============================================================
# PART 31 - SAVE TRAINED MODELS
# ============================================================

models_dir = os.path.join(OUTPUT_DIR, "Trained_Models")
os.makedirs(models_dir, exist_ok=True)

for name, model in best_models.items():
    safe_name = name.replace(" ", "_")
    joblib.dump(model, os.path.join(models_dir, f"{safe_name}_H2_Model.joblib"))

print(f"\nTrained models saved to:\n{models_dir}")


# ============================================================
# PART 32 - FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("ML-MILNI H2 ANALYSIS COMPLETED")
print("=" * 70)

best_row = results_df.iloc[0]
print(f"\nBest model : {best_model_name}")
print(f"Test R²    : {best_row['Test_R2']:.4f}")
print(f"Test RMSE  : {best_row['Test_RMSE']:.4f}")
print(f"Test MAE   : {best_row['Test_MAE']:.4f}")
print(f"Test MSE   : {best_row['Test_MSE']:.4f}")
print(f"\nResults folder:\n{OUTPUT_DIR}")

print("\nGenerated visualization groups:")
print("1. Actual vs Predicted")
print("2. Combined model prediction")
print("3. Residual distribution")
print("4. Combined residual density")
print("5. Learning curves")
print("6. Taylor diagram")
print("7. Model comparison")
print("8. Feature importance")
print("9. Correlation heatmap")
print("10. SHAP analysis")
print("\nAll figures are saved as TIFF at 600 DPI.")
print("\nDONE.")
