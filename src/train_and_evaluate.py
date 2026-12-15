"""Pelatihan, Hyperparameter Tuning (GridSearchCV & RandomizedSearchCV), Evaluasi, Error Analysis,
dan penyimpanan artefak model terbaik untuk deployment Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import (
    ALL_NUMERICAL_FEATURES,
    CITY_TIER_ORDER,
    DROPPED_COLUMNS,
    EVFeatureEngineer,
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    RAW_NUMERICAL_FEATURES,
    TARGET_COLUMN,
    build_column_transformer,
)

DATA_PATH = BASE_DIR / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 140


def bootstrap_macro_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42):
    """Menghitung 95% confidence interval untuk Macro F1-Score dengan metode bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def build_imb_pipeline(estimator) -> ImbPipeline:
    """Menggabungkan FeatureEngineer + ColumnTransformer + SMOTE + Classifier dalam satu Pipeline anti-leakage."""
    return ImbPipeline(
        steps=[
            ("feature_engineer", EVFeatureEngineer()),
            ("column_transformer", build_column_transformer(iqr_factor=3.0)),
            ("smote", SMOTE(random_state=42)),
            ("classifier", estimator),
        ]
    )


def main():
    df = pd.read_csv(DATA_PATH)

    # Pisahkan fitur input (X) dan target (y), buang kolom ID & data leakage
    X = df.drop(columns=DROPPED_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    class_names = sorted(y.unique().tolist())
    severe_class = "Tier 4 - Severe Fast-Charge/Overheat Stress"

    # Strict Featurization Ordering: Split Train (80%) & Test (20%) SEBELUM preprocessing apa pun
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 0. Naive Baseline (Majority Class)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    baseline_metrics = {
        "model_name": "Naive Baseline (Majority Class)",
        "test_accuracy": round(float(accuracy_score(y_test, dummy_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, dummy_pred, average="macro")), 4),
        "test_weighted_f1": round(float(f1_score(y_test, dummy_pred, average="weighted")), 4),
        "tier4_recall": 0.0,
    }

    # Definisi 3 Algoritma ML berbeda keluarga + Ruang Pencarian Tuning
    model_specs = [
        {
            "key": "logreg",
            "display_name": "Logistic Regression",
            "search_type": "GridSearchCV",
            "base_estimator": LogisticRegression(max_iter=2000, random_state=42),
            "param_space": {
                "column_transformer__num__iqr_clipper__factor": [2.5, 3.0],
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
        },
        {
            "key": "rf",
            "display_name": "Random Forest",
            "search_type": "RandomizedSearchCV",
            "base_estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
            "param_space": {
                "classifier__n_estimators": [120, 200, 300],
                "classifier__max_depth": [10, 15, 20, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.5],
            },
            "n_iter": 12,
        },
        {
            "key": "hgb",
            "display_name": "HistGradientBoosting",
            "search_type": "RandomizedSearchCV",
            "base_estimator": HistGradientBoostingClassifier(random_state=42),
            "param_space": {
                "classifier__learning_rate": [0.03, 0.05, 0.1, 0.15],
                "classifier__max_iter": [120, 200, 300],
                "classifier__max_leaf_nodes": [15, 31, 63],
                "classifier__min_samples_leaf": [10, 20, 40],
                "classifier__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            },
            "n_iter": 12,
        },
    ]

    results = []
    fitted_models = {}
    test_predictions = {}

    for spec in model_specs:
        print(f"=== Melatih & Tuning {spec['display_name']} ({spec['search_type']}) ===")
        pipe = build_imb_pipeline(spec["base_estimator"])

        # Skor CV sebelum tuning (default hyperparameter)
        untuned_cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
        )

        t0 = time.perf_counter()
        if spec["search_type"] == "GridSearchCV":
            search = GridSearchCV(
                estimator=pipe,
                param_grid=spec["param_space"],
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=spec["param_space"],
                n_iter=spec["n_iter"],
                cv=cv,
                scoring="f1_macro",
                random_state=42,
                n_jobs=-1,
                refit=True,
            )

        search.fit(X_train, y_train)
        tuning_time_sec = time.perf_counter() - t0

        best_model = search.best_estimator_
        fitted_models[spec["key"]] = best_model

        # Ukur latensi inferensi pada test set (ms per 1.000 sampel)
        t_inf = time.perf_counter()
        y_pred = best_model.predict(X_test)
        inf_ms_per_sample = ((time.perf_counter() - t_inf) / len(X_test)) * 1000.0
        y_proba = best_model.predict_proba(X_test)
        test_predictions[spec["key"]] = (y_pred, y_proba)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        weighted_f1 = f1_score(y_test, y_pred, average="weighted")
        macro_prec = precision_score(y_test, y_pred, average="macro")
        macro_rec = recall_score(y_test, y_pred, average="macro")
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        ci_low, ci_high = bootstrap_macro_f1_ci(y_test.to_numpy(), y_pred)

        rep_dict = classification_report(y_test, y_pred, output_dict=True)
        tier4_rec = rep_dict[severe_class]["recall"]
        tier4_f1 = rep_dict[severe_class]["f1-score"]

        res = {
            "key": spec["key"],
            "model_name": spec["display_name"],
            "tuning_method": spec["search_type"],
            "untuned_cv_macro_f1": round(float(untuned_cv_scores.mean()), 4),
            "tuned_cv_macro_f1": round(float(search.best_score_), 4),
            "tuned_cv_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
            "best_params": search.best_params_,
            "test_accuracy": round(float(acc), 4),
            "test_macro_f1": round(float(macro_f1), 4),
            "test_macro_f1_ci95": [round(ci_low, 4), round(ci_high, 4)],
            "test_weighted_f1": round(float(weighted_f1), 4),
            "test_macro_precision": round(float(macro_prec), 4),
            "test_macro_recall": round(float(macro_rec), 4),
            "test_roc_auc_ovr": round(float(roc_auc), 4),
            "tier4_severe_recall": round(float(tier4_rec), 4),
            "tier4_severe_f1": round(float(tier4_f1), 4),
            "tuning_time_sec": round(float(tuning_time_sec), 2),
            "inference_ms_per_row": round(float(inf_ms_per_sample), 4),
            "per_class_report": rep_dict,
        }
        results.append(res)
        print(
            f"  -> Untuned CV F1: {res['untuned_cv_macro_f1']:.4f} | "
            f"Tuned CV F1: {res['tuned_cv_macro_f1']:.4f} | "
            f"Test Macro F1: {res['test_macro_f1']:.4f} (95% CI: {ci_low:.4f}-{ci_high:.4f}) | "
            f"Tier-4 Recall: {res['tier4_severe_recall']:.4f}"
        )

    # Pilih model terbaik berdasarkan Test Macro F1 (utama) dan Tier 4 Severe Recall
    results_sorted = sorted(
        results,
        key=lambda r: (r["test_macro_f1"], r["tier4_severe_recall"], r["tuned_cv_macro_f1"]),
        reverse=True,
    )
    best_res = results_sorted[0]
    best_key = best_res["key"]
    best_pipeline = fitted_models[best_key]
    best_pred, best_proba = test_predictions[best_key]

    # Simpan model juara untuk aplikasi Streamlit
    joblib.dump(best_pipeline, MODEL_DIR / "best_ev_stress_pipeline.joblib")

    # Grafik 5: Perbandingan Metrik 3 Model + Baseline
    fig, ax = plt.subplots(figsize=(10, 5.2))
    names = [r["model_name"] for r in results]
    x = np.arange(len(names))
    width = 0.24

    b1 = ax.bar(x - width, [r["tuned_cv_macro_f1"] for r in results], width, label="5-Fold CV Macro F1", color="#457b9d")
    b2 = ax.bar(x, [r["test_macro_f1"] for r in results], width, label="Test Macro F1", color="#2a9d8f")
    b3 = ax.bar(x + width, [r["tier4_severe_recall"] for r in results], width, label="Tier 4 (Severe) Recall", color="#e63946")

    ax.axhline(baseline_metrics["test_macro_f1"], color="gray", linestyle="--", linewidth=1.2,
               label=f"Naive Baseline Macro F1 ({baseline_metrics['test_macro_f1']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor Metrik (0 - 1)")
    ax.set_title("Perbandingan Performa 3 Algoritma ML Setelah Hyperparameter Tuning", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_model_comparison.png")
    plt.close()

    # Grafik 6: Confusion Matrix Ketiga Model pada Holdout Test Set (2.000 Sesi)
    short_labels = ["Tier 1", "Tier 2", "Tier 3", "Tier 4"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for idx, r in enumerate(results):
        k = r["key"]
        yp, _ = test_predictions[k]
        cm = confusion_matrix(y_test, yp, labels=class_names)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=short_labels, yticklabels=short_labels, ax=axes[idx]
        )
        axes[idx].set_title(f"{r['model_name']}\n(Macro F1 = {r['test_macro_f1']:.4f})", fontweight="bold")
        axes[idx].set_xlabel("Prediksi Model")
        axes[idx].set_ylabel("Kelas Aktual" if idx == 0 else "")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_confusion_matrices.png")
    plt.close()

    # Grafik 7: Permutation Feature Importance pada Model Terbaik (Interpretasi Model)
    perm = permutation_importance(
        best_pipeline, X_test, y_test, scoring="f1_macro", n_repeats=8, random_state=42, n_jobs=-1
    )
    imp_df = pd.DataFrame(
        {"feature": X_test.columns, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}
    ).sort_values("importance_mean", ascending=False)

    top_imp = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"], color="#264653", alpha=0.9)
    ax.set_title(f"Top 12 Fitur Paling Berpengaruh ({best_res['model_name']} - Permutation Importance)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Penurunan Macro F1-Score Saat Fitur Diacak")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_feature_importance.png")
    plt.close()

    # Error Analysis & Slice Analysis pada Model Terbaik
    err_df = X_test.copy()
    err_df["actual_tier"] = y_test.values
    err_df["predicted_tier"] = best_pred
    err_df["is_error"] = err_df["actual_tier"] != err_df["predicted_tier"]

    total_errors = int(err_df["is_error"].sum())
    error_rate_pct = round(total_errors / len(err_df) * 100, 2)

    slice_by_infra = {}
    for infra, grp in err_df.groupby("charging_infrastructure_type"):
        slice_by_infra[infra] = {
            "n_samples": int(len(grp)),
            "n_errors": int(grp["is_error"].sum()),
            "macro_f1": round(float(f1_score(grp["actual_tier"], grp["predicted_tier"], average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(grp["actual_tier"], grp["predicted_tier"])), 4),
        }

    misclassified_samples = (
        err_df[err_df["is_error"]][
            [
                "charging_infrastructure_type",
                "peak_charging_hour",
                "ambient_temperature_celsius",
                "initial_soc_pct",
                "battery_health_soh_pct",
                "effective_charging_speed_kw",
                "actual_tier",
                "predicted_tier",
            ]
        ]
        .head(10)
        .to_dict(orient="records")
    )

    # Simpan metadata lengkap untuk Streamlit App & Laporan
    brand_capacity_map = (
        df.groupby("vehicle_brand_model")["battery_capacity_kwh"].first().to_dict()
    )
    brand_efficiency_map = (
        df.groupby("vehicle_brand_model")["energy_efficiency_kwh_per_km"].median().round(4).to_dict()
    )

    metadata = {
        "best_model_key": best_key,
        "best_model_name": best_res["model_name"],
        "class_names": class_names,
        "baseline_metrics": baseline_metrics,
        "models_comparison": results,
        "feature_importance": imp_df.round(5).to_dict(orient="records"),
        "error_analysis": {
            "test_samples": int(len(err_df)),
            "total_errors": total_errors,
            "error_rate_pct": error_rate_pct,
            "slice_by_infrastructure": slice_by_infra,
            "sample_misclassifications": misclassified_samples,
        },
        "ui_options": {
            "provinces": sorted(df["province"].unique().tolist()),
            "city_tiers": CITY_TIER_ORDER,
            "vehicle_brands": sorted(df["vehicle_brand_model"].unique().tolist()),
            "brand_capacity_kwh": {k: float(v) for k, v in brand_capacity_map.items()},
            "brand_efficiency_kwh_per_km": {k: float(v) for k, v in brand_efficiency_map.items()},
            "user_segments": sorted(df["user_segment"].unique().tolist()),
            "infrastructure_types": sorted(df["charging_infrastructure_type"].unique().tolist()),
            "payment_methods": sorted(df["payment_method"].unique().tolist()),
            "peak_hours": sorted(df["peak_charging_hour"].unique().tolist()),
            "feature_columns_order": X.columns.tolist(),
        },
    }

    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (REPORT_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nModel terbaik terpilih: {best_res['model_name']} (Test Macro F1 = {best_res['test_macro_f1']:.4f})")
    print(f"Total error pada 2.000 data uji: {total_errors} baris ({error_rate_pct}%)")


if __name__ == "__main__":
    main()
