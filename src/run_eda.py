"""Script EDA & pemeriksaan kualitas data yang menghasilkan grafik dan ringkasan statistik."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 140


def main():
    df = pd.read_csv(DATA_PATH)

    # 1. Pemeriksaan kualitas data: missing values, duplikat, outlier IQR (1.5x)
    missing_counts = df.isnull().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["charging_session_id"].duplicated().sum())

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    outlier_summary = {}
    for c in num_cols:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[c] < low) | (df[c] > high)).sum())
        if n_out > 0:
            outlier_summary[c] = {
                "outlier_count": n_out,
                "outlier_pct": round(n_out / len(df) * 100, 2),
                "q1": round(float(q1), 4),
                "q3": round(float(q3), 4),
                "min": round(float(df[c].min()), 4),
                "max": round(float(df[c].max()), 4),
            }

    target_counts = df["charging_stress_tier"].value_counts().sort_index()

    # Grafik 1: Distribusi Kelas Target (Imbalance Check)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#2a9d8f", "#457b9d", "#f4a261", "#e63946"]
    bars = ax.barh(target_counts.index, target_counts.values, color=colors)
    ax.set_title("Distribusi Kelas Target: Charging Stress Tier (10.000 Sesi)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Jumlah Sesi Pengisian")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 80, bar.get_y() + bar.get_height() / 2, f"{int(w):,} ({w/len(df)*100:.1f}%)", va="center", fontsize=10)
    ax.set_xlim(0, max(target_counts.values) * 1.22)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_target_distribution.png")
    plt.close()

    # Grafik 2: Suhu Ambien vs Initial SoC berdasarkan Charging Stress Tier
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    tier_order = sorted(df["charging_stress_tier"].unique())
    short_labels = ["Tier 1\n(Optimal)", "Tier 2\n(Normal)", "Tier 3\n(Elevated)", "Tier 4\n(Severe)"]

    sns.boxplot(
        data=df, x="charging_stress_tier", y="ambient_temperature_celsius",
        order=tier_order, hue="charging_stress_tier", palette=colors, legend=False, ax=axes[0]
    )
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(short_labels)
    axes[0].set_title("Distribusi Suhu Udara (°C) per Stress Tier", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Suhu Ambien (°C)")

    sns.boxplot(
        data=df, x="charging_stress_tier", y="initial_soc_pct",
        order=tier_order, hue="charging_stress_tier", palette=colors, legend=False, ax=axes[1]
    )
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(short_labels)
    axes[1].set_title("Distribusi Baterai Awal / Initial SoC (%) per Stress Tier", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Initial SoC (%)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_temp_and_soc_by_tier.png")
    plt.close()

    # Grafik 3: Analisis Outlier Kecepatan & Durasi Charging per Infrastruktur
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    sns.boxplot(
        data=df, y="charging_infrastructure_type", x="effective_charging_speed_kw",
        hue="charging_infrastructure_type", palette="Set2", legend=False, ax=axes[0]
    )
    axes[0].set_title("Outlier Kecepatan Efektif (kW) per Infrastruktur", fontweight="bold")
    axes[0].set_xlabel("Effective Charging Speed (kW)")
    axes[0].set_ylabel("")

    ct = pd.crosstab(df["charging_infrastructure_type"], df["charging_stress_tier"], normalize="index") * 100
    ct[tier_order].plot(kind="barh", stacked=True, color=colors, ax=axes[1])
    axes[1].set_title("Proporsi Stress Tier per Jenis Infrastruktur (%)", fontweight="bold")
    axes[1].set_xlabel("Persentase (%)")
    axes[1].set_ylabel("")
    axes[1].legend(labels=["Tier 1", "Tier 2", "Tier 3", "Tier 4"], loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_outliers_and_infra.png")
    plt.close()

    # Grafik 4: Heatmap Korelasi Fitur Numerik Utama
    selected_num = [
        "battery_capacity_kwh", "initial_soc_pct", "final_soc_pct",
        "energy_consumed_kwh", "charging_duration_minutes", "charging_cost_idr",
        "daily_travel_distance_km", "ambient_temperature_celsius",
        "energy_efficiency_kwh_per_km", "battery_health_soh_pct",
        "effective_charging_speed_kw"
    ]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    corr = df[selected_num].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriks Korelasi Fitur Numerik Telemetri EV", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_correlation_heatmap.png")
    plt.close()

    summary = {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "missing_total": int(sum(missing_counts.values())),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "target_distribution": {k: int(v) for k, v in target_counts.items()},
        "outliers_1_5_iqr": outlier_summary,
    }
    out_json = BASE_DIR / "reports" / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
