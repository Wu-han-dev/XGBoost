"""
Automatic multi-scale XGBoost-SHAP screening for carbon-storage drivers.

Example:
    python scale_xgb_shap_auto.py --base "YOUR PATH"

Required packages:
    pandas numpy scikit-learn xgboost shap optuna matplotlib openpyxl joblib

The script scans A2000Z, A2500Z, A3000Z, A3500Z, A4000Z, A4500Z and A5000Z
under --base, trains one XGBoost regressor per available CSV using identical
data-splitting and Optuna settings, ranks scales by test RMSE, then runs SHAP
on the best scale and exports reusable tables/figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def check_dependencies():
    missing = []
    for pkg, module in [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("shap", "shap"),
        ("optuna", "optuna"),
        ("matplotlib", "matplotlib"),
        ("openpyxl", "openpyxl"),
        ("joblib", "joblib"),
    ]:
        try:
            __import__(module)
        except Exception:
            missing.append(pkg)
    if missing:
        raise SystemExit(
            "Missing packages: "
            + ", ".join(missing)
            + "\nInstall them in your Python environment, for example:\n"
            + "  pip install pandas numpy scikit-learn xgboost shap optuna matplotlib openpyxl joblib"
        )


check_dependencies()

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBRegressor


FEATURE_NAMES = {
    "X1": "距一级道路距离",
    "X2": "距二级道路距离",
    "X3": "距三级道路距离",
    "X4": "距四级道路距离",
    "X5": "坡向",
    "X6": "高程",
    "X7": "人均GDP",
    "X8": "距高速公路距离",
    "X9": "距居民点距离",
    "X10": "归一化植被指数",
    "X11": "夜间灯光指数",
    "X12": "人口密度",
    "X13": "年均降水",
    "X14": "距河流距离",
    "X15": "坡度",
    "X16": "土壤类型",
    "X17": "年均温度",
    "X18": "距铁路距离",
}


def discover_scale_files(base: Path) -> dict[int, Path]:
    candidates = {
        2000: base / "A2000Z" / "2000ZCSV.csv",
        2500: base / "A2500Z" / "2500ZCSV.csv",
        3000: base / "A3000Z" / "3000ZCSV.csv",
        3500: base / "A3500Z" / "3500ZCSV.csv",
        4000: base / "A4000Z" / "4000ZCSV.csv",
        4500: base / "A4500Z" / "4500.csv",
        5000: base / "A5000Z" / "5000ZCSV.csv",
    }
    return {scale: path for scale, path in candidates.items() if path.exists()}


def load_xy(path: Path):
    df = pd.read_csv(path)
    required = ["Y"] + [f"X{i}" for i in range(1, 19)]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    df = df[required].replace([np.inf, -np.inf], np.nan).dropna()
    return df.drop(columns=["Y"]), df["Y"], len(df)


def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))


def suggest_params(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 250, 1200),
        "max_depth": trial.suggest_int("max_depth", 2, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "subsample": trial.suggest_float("subsample", 0.60, 1.00),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.00),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    }


def optimize_model(X_train, y_train, n_trials: int, cv_folds: int):
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    def objective(trial):
        params = suggest_params(trial)
        model = XGBRegressor(**params)
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
        )
        return -float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def train_one_scale(scale: int, path: Path, out_dir: Path, args):
    X, y, n = load_xy(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    best_params, cv_rmse = optimize_model(X_train, y_train, args.trials, args.cv)
    params = {
        **best_params,
        "objective": "reg:squarederror",
        "random_state": args.random_state,
        "n_jobs": -1,
        "tree_method": "hist",
    }
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    metrics = {
        "scale_m": scale,
        "csv": str(path),
        "n_samples": n,
        "cv_rmse": cv_rmse,
        "train_r2": r2_score(y_train, pred_train),
        "train_rmse": rmse(y_train, pred_train),
        "train_mae": mean_absolute_error(y_train, pred_train),
        "test_r2": r2_score(y_test, pred_test),
        "test_rmse": rmse(y_test, pred_test),
        "test_mae": mean_absolute_error(y_test, pred_test),
        "best_params": json.dumps(best_params, ensure_ascii=False),
    }
    scale_dir = out_dir / f"scale_{scale}"
    scale_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"observed": y_test, "predicted": pred_test, "residual": y_test - pred_test}).to_csv(
        scale_dir / "test_true_pred.csv", index=False, encoding="utf-8-sig"
    )
    joblib.dump(model, scale_dir / "xgboost_model.pkl")
    (scale_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    return metrics, model, X, y


def run_shap(best_scale: int, model, X: pd.DataFrame, out_dir: Path, max_background: int):
    shap_dir = out_dir / f"scale_{best_scale}" / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    sample = X.sample(n=min(len(X), max_background), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    shap_df = pd.DataFrame(shap_values, columns=sample.columns)
    importance = pd.DataFrame({
        "feature": sample.columns,
        "因子名称": [FEATURE_NAMES.get(c, c) for c in sample.columns],
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance["contribution_pct"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum() * 100

    sample.to_csv(shap_dir / "feature_values.csv", index=False, encoding="utf-8-sig")
    shap_df.add_prefix("SHAP_").to_csv(shap_dir / "shap_values.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(shap_dir / "shap_importance.csv", index=False, encoding="utf-8-sig")

    shap.summary_plot(shap_values, sample, show=False, max_display=18)
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_summary.png", dpi=300)
    plt.close()

    for feature in importance["feature"].head(8):
        shap.dependence_plot(feature, shap_values, sample, show=False, interaction_index=None)
        plt.tight_layout()
        plt.savefig(shap_dir / f"dependence_{feature}.png", dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=r"E:\python chapter\XgBoost")
    parser.add_argument("--out", default=r"E:\python chapter\XgBoost\outputs")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-shap-sample", type=int, default=5000)
    args = parser.parse_args()

    base = Path(args.base)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scale_files = discover_scale_files(base)
    if not scale_files:
        raise SystemExit(f"No scale CSV files found under {base}")

    all_metrics = []
    models = {}
    xy_cache = {}
    for scale, path in sorted(scale_files.items()):
        print(f"Training scale {scale} m from {path}")
        metrics, model, X, y = train_one_scale(scale, path, out_dir, args)
        all_metrics.append(metrics)
        models[scale] = model
        xy_cache[scale] = (X, y)

    metrics_df = pd.DataFrame(all_metrics).sort_values("test_rmse")
    metrics_df.to_csv(out_dir / "scale_comparison_metrics.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_dir / "scale_comparison_metrics.xlsx", engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="scale_metrics", index=False)

    best_scale = int(metrics_df.iloc[0]["scale_m"])
    X_best, _ = xy_cache[best_scale]
    run_shap(best_scale, models[best_scale], X_best, out_dir, args.max_shap_sample)

    print("Best scale:", best_scale)
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()
