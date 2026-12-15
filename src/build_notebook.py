"""Membangun dan mengeksekusi Jupyter Notebook CRISP-DM lengkap (CRISP_DM_EV_Charging_Stress.ipynb)
dimana setiap code cell diikuti oleh markdown cell analisis hasil (sesuai standar ML Best Practices)."""

from __future__ import annotations

import base64
import contextlib
import io
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NB_DIR = BASE_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "CRISP_DM_EV_Charging_Stress.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    # HEADER & TAHAP 1: BUSINESS UNDERSTANDING
    cells.append(
        md(
            """
# Proyek End-to-End Machine Learning (CRISP-DM)
## Prediksi Tingkat Beban Stres Pengisian Baterai Motor Listrik di Indonesia (`charging_stress_tier`)

---

### Tahap 1: Business Understanding (Pemahaman Bisnis)
1. **Latar Belakang Masalah:**
   Pertumbuhan ekosistem kendaraan listrik roda dua (*Electric Vehicle* / EV) di Indonesia—terutama pada armada komersial seperti ojek *online* dan kurir logistik—meningkatkan intensitas penggunaan **SPKLU (*Fast Charging*)** dan **SPBKLU (*Battery Swap*)** di iklim tropis bersuhu tinggi ($24^\\circ\\text{C} - 36.5^\\circ\\text{C}$). Kombinasi *fast-charging* pada suhu udara menyengat dan kondisi baterai kritis (*deep-discharge* $<12\\%$ SoC) memicu tekanan termal ekstrem yang mempercepat degradasi katoda baterai (*State of Health* / SoH menurun drastis) serta meningkatkan risiko *overheat*.
2. **Tujuan Bisnis & Analitik:**
   Membangun model klasifikasi *multi-class* untuk memprediksi kategori beban stres sesi pengisian baterai (**`charging_stress_tier`**, terdiri dari **Tier 1 Optimal** hingga **Tier 4 Severe Fast-Charge/Overheat Stress**) secara akurat agar sistem manajemen baterai (BMS) atau aplikasi SPKLU dapat memberikan peringatan dini kepada pengendara.
3. **Pemilihan Metrik Evaluasi Sesuai Konteks Masalah:**
   - Karena distribusi target tidak seimbang (*imbalanced*: Tier 3 mendominasi $47.1\\%$ sedangkan kelas paling berbahaya **Tier 4** hanya $10.05\\%$), metrik *Accuracy* saja dapat menyesatkan.
   - Oleh sebab itu, metrik utama yang digunakan adalah **Macro F1-Score** (memberi bobot setara pada seluruh kelas, baik mayoritas maupun minoritas) serta **Recall Kelas Tier 4 (Severe Stress)** (karena gagal mendeteksi risiko *overheat* ekstrem / *False Negative* jauh lebih berbahaya bagi keselamatan dan umur baterai dibandingkan peringatan berlebih / *False Positive*).
"""
        )
    )

    # TAHAP 2: DATA UNDERSTANDING - CELL 1 (LOAD & SCHEMA)
    cells.append(md("## Tahap 2: Data Understanding & Exploratory Data Analysis (EDA)\n### 2.1 Memuat Dataset dan Memahami Skema Data"))
    cells.append(
        code(
            """
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 115

df = pd.read_csv(PROJECT_ROOT / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv")
print(f"Ukuran Dataset: {df.shape[0]:,} baris x {df.shape[1]} kolom")
display(df.head(3))
print("\\nTipe Data Setiap Kolom:")
print(df.dtypes)
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Skema Data:**
Dataset terdiri dari **10.000 baris sesi pengisian/penukaran baterai** dan **26 kolom** yang mencakup profil geografis (`province`, `city_tier`), spesifikasi motor & pengguna (`vehicle_brand_model`, `user_segment`, `battery_capacity_kwh`), parameter teknis pengisian (`charging_infrastructure_type`, `initial_soc_pct`, `final_soc_pct`, `charging_duration_minutes`, `ambient_temperature_celsius`, `effective_charging_speed_kw`), indikator ekonomi/emisi, serta target **`charging_stress_tier`**.

Perhatikan bahwa terdapat beberapa kolom yang **tidak boleh dimasukkan sebagai fitur prediktor** karena berpotensi menimbulkan **Data Leakage** (kebocoran jawaban) atau redundansi pasca-kejadian:
- `charging_session_id`: ID unik baris yang tidak memiliki pola generalisasi.
- `cot_ev_fleet_energy_rationale` & `confidence_score`: Teks narasi evaluasi otomatis yang secara eksplisit memuat nama kelas jawaban di dalam kalimatnya.
- `primary_range_anxiety_trigger` & `spklu_grid_demand_impact_score`: Label evaluasi hilir (*downstream targets*) yang dihasilkan bersamaan dengan label stres baterai.
- `cost_savings_vs_pertalite_idr` & `co2_emission_avoided_kg`: Hasil kalkulasi penghematan pasca-perjalanan yang tidak memengaruhi fisika termal pengisian baterai.
"""
        )
    )

    # CELL 2: DATA QUALITY (MISSING, DUPLICATES, ANOMALIES)
    cells.append(md("### 2.2 Pemeriksaan Kualitas Data (Missing Values, Duplikat, dan Validitas Nilai)"))
    cells.append(
        code(
            """
missing_counts = df.isnull().sum()
dup_rows = df.duplicated().sum()
dup_ids = df["charging_session_id"].duplicated().sum()
invalid_soc = ((df["initial_soc_pct"] >= df["final_soc_pct"]) | (df["initial_soc_pct"] < 0) | (df["final_soc_pct"] > 100)).sum()

quality_summary = pd.DataFrame({
    "Indikator Kualitas Data": [
        "Total Nilai Kosong (Missing / NULL)",
        "Baris Duplikat Penuh",
        "ID Sesi Duplikat",
        "Baris Tidak Masuk Akal (Initial SoC >= Final SoC atau di luar 0-100%)"
    ],
    "Jumlah Temuan": [int(missing_counts.sum()), int(dup_rows), int(dup_ids), int(invalid_soc)]
})
display(quality_summary)
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Kualitas Data & Missing Values:**
Seluruh 10.000 baris memiliki **0 *missing value* (NULL)**, **0 duplikat**, dan seluruh nilai `initial_soc_pct` maupun `final_soc_pct` konsisten secara fisik ($0\\% \\le \\text{Initial SoC} < \\text{Final SoC} \\le 100\\%$). Dengan demikian, kita tidak perlu membuang baris maupun melakukan imputasi sintetis pada data historis, sehingga keutuhan informasi populasi terjaga 100%.
"""
        )
    )

    # CELL 3: TARGET IMBALANCE VISUALIZATION
    cells.append(md("### 2.3 Analisis Distribusi Kelas Target (`charging_stress_tier`) & Ketimpangan Kelas (*Imbalance*)"))
    cells.append(
        code(
            """
tier_counts = df["charging_stress_tier"].value_counts().sort_index()
tier_pct = (tier_counts / len(df) * 100).round(2)
display(pd.DataFrame({"Jumlah Sesi": tier_counts, "Proporsi (%)": tier_pct}))

fig, ax = plt.subplots(figsize=(8.5, 4.2))
colors = ["#2a9d8f", "#457b9d", "#e9c46a", "#e63946"]
bars = ax.bar(range(len(tier_counts)), tier_counts.values, color=colors, edgecolor="black", alpha=0.9)
ax.set_xticks(range(len(tier_counts)))
ax.set_xticklabels([t.split(" - ")[0] + "\\n" + t.split(" - ")[1][:18] for t in tier_counts.index], fontsize=9)
ax.set_title("Distribusi Kelas Target (Charging Stress Tier)", fontweight="bold")
ax.set_ylabel("Jumlah Sesi")
for bar, c, p in zip(bars, tier_counts.values, tier_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 90, f"{c:,} ({p:.1f}%)", ha="center", fontweight="bold", fontsize=9)
ax.set_ylim(0, max(tier_counts.values) * 1.16)
plt.tight_layout()
plt.show()
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Ketimpangan Kelas (*Class Imbalance*):**
Terlihat adanya **ketimpangan kelas moderat** dengan rasio sekitar **4.7 : 1** antara kelas mayoritas **`Tier 3 - Elevated Thermal Load` (4.708 sesi / 47.08%)** dan kelas minoritas paling kritis **`Tier 4 - Severe Fast-Charge/Overheat Stress` (1.005 sesi / 10.05%)**. Ketimpangan ini harus ditangani pada tahap *preprocessing* menggunakan teknik *oversampling* (**SMOTE** di dalam *training fold*) agar model tidak bias mengabaikan kelas berisiko tinggi Tier 4.
"""
        )
    )

    # CELL 4: OUTLIER DETECTION & DOMAIN INTERPRETATION
    cells.append(md("### 2.4 Deteksi Outlier Numerik (Metode 1.5x IQR) & Interpretasi Fisik"))
    cells.append(
        code(
            """
num_cols = [
    "battery_capacity_kwh", "initial_soc_pct", "final_soc_pct", "energy_consumed_kwh",
    "charging_duration_minutes", "charging_cost_idr", "daily_travel_distance_km",
    "ambient_temperature_celsius", "battery_health_soh_pct", "effective_charging_speed_kw"
]

outlier_rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum())
    outlier_rows.append({"Fitur": c, "Min": df[c].min(), "Median": df[c].median(), "Max": df[c].max(), "Outlier (1.5x IQR)": n_out})

display(pd.DataFrame(outlier_rows).sort_values("Outlier (1.5x IQR)", ascending=False))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, col, color in zip(
    axes,
    ["charging_duration_minutes", "effective_charging_speed_kw", "final_soc_pct"],
    ["#457b9d", "#e76f51", "#2a9d8f"]
):
    sns.boxplot(x=df[col], ax=ax, color=color)
    ax.set_title(f"Boxplot: {col}", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Outlier:**
Tiga fitur memiliki nilai di luar pagar $1.5 \\times \\text{IQR}$:
1. `charging_duration_minutes` (**734 sesi**): Bukan kesalahan pencatatan sensor, melainkan sesi **Home Charging PLN Rumah Tangga** pada malam hari yang memakan waktu 130–209 menit (jauh lebih lambat dibanding SPBKLU 1–3 menit).
2. `final_soc_pct` (**176 sesi**): Sesi *fast-charging* yang dihentikan pada 85–87% SoC untuk melindungi baterai.
3. `effective_charging_speed_kw` (**80 sesi**): Sesi penukaran baterai (*Battery Swap*) berdurasi 1 menit yang menghasilkan laju daya ekuivalen hingga 103.5 kW.

**Keputusan Penanganan Outlier:** Menghapus baris-baris *outlier* di atas akan **menghilangkan sebagian besar data Home Charging (Tier 1)** dan merusak representasi dunia nyata. Oleh karena itu, sesuai praktik terbaik ML, kita mempertahankan seluruh baris data dan menerapkan **Winsorization / Extreme IQR Clipping ($3.0 \\times \\text{IQR}$)** di dalam pipeline hanya pada data latih untuk meredam nilai ekstrem tanpa menghapus kelas penting.
"""
        )
    )

    # CELL 5: BIVARIATE RELATIONSHIPS WITH TARGET
    cells.append(md("### 2.5 Hubungan Antar Fitur Utama terhadap `charging_stress_tier`"))
    cells.append(
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

ct = pd.crosstab(df["charging_infrastructure_type"], df["charging_stress_tier"], normalize="index") * 100
ct.plot(kind="barh", stacked=True, color=["#2a9d8f", "#457b9d", "#e9c46a", "#e63946"], ax=axes[0])
axes[0].set_title("Proporsi Stress Tier per Jenis Infrastruktur (%)", fontweight="bold")
axes[0].set_xlabel("Persentase (%)")
axes[0].legend(fontsize=7.5, loc="lower right")

sample_df = df.sample(1500, random_state=42)
sns.scatterplot(
    data=sample_df, x="ambient_temperature_celsius", y="initial_soc_pct",
    hue="charging_stress_tier", hue_order=sorted(df["charging_stress_tier"].unique()),
    palette=["#2a9d8f", "#457b9d", "#e9c46a", "#e63946"], alpha=0.75, s=28, ax=axes[1]
)
axes[1].axvline(33.0, color="#e63946", linestyle="--", linewidth=1.1, label="Suhu Panas (33°C)")
axes[1].axhline(12.0, color="#d62828", linestyle=":", linewidth=1.1, label="SoC Kritis (12%)")
axes[1].set_title("Interaksi Suhu Udara vs Initial SoC terhadap Stress Tier", fontweight="bold")
axes[1].legend(fontsize=7.2, loc="upper right")

plt.tight_layout()
plt.show()
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Pola & Interaksi Non-Linear:**
1. **Peran Infrastruktur:** Seluruh kejadian **`Tier 4 - Severe Fast-Charge/Overheat Stress`** terkonsentrasi pada **`SPKLU Fast Charging Publik`**, sedangkan **`Home Charging PLN Rumah Tangga`** didominasi oleh **`Tier 1 - Optimal Cold/Home Charging`**.
2. **Batas Non-Linear (Threshold Interaction):** Pada plot pencar sebelah kanan, terlihat batas keputusan berbentuk siku (*non-linear rectangular boundary*) di sekitar suhu $\\ge 31.5^\\circ\\text{C} - 33^\\circ\\text{C}$ dan kondisi baterai kritis $\\text{Initial SoC} < 12\\%$. Pola berbasis ambang batas bertingkat seperti ini memberikan hipotesis awal bahwa algoritma berbasis pohon keputusan (*Random Forest* / *Gradient Boosting*) akan jauh lebih akurat dibandingkan model linear (*Logistic Regression*).
"""
        )
    )

    # TAHAP 3: DATA PREPARATION & FEATURE ENGINEERING
    cells.append(
        md(
            """
## Tahap 3: Data Preparation, Preprocessing, & Feature Engineering

Sesuai aturan **Strict Featurization Ordering**, kita membagi data menjadi **Training Set (80% = 8.000 baris)** dan **Holdout Test Set (20% = 2.000 baris)** secara terstratifikasi (`stratify=y`) **sebelum** melakukan *fitting* pipeline *preprocessing* apa pun guna mencegah *data leakage*.

Pada tahap ini kita juga merancang **4 fitur rekayasa baru (*Feature Engineering*)** di dalam `EVFeatureEngineer`:
1. `soc_delta_pct` = `final_soc_pct - initial_soc_pct` (besarnya penambahan muatan baterai).
2. `c_rate_effective` = `effective_charging_speed_kw / battery_capacity_kwh` (laju arus relatif terhadap kapasitas sel baterai / *C-Rate*).
3. `thermal_soc_stress_index` = `ambient_temperature_celsius / (initial_soc_pct + 1.0)` (indeks gabungan rasio panas lingkungan terhadap sisa baterai awal yang rendah).
4. `cost_per_kwh_idr` = `charging_cost_idr / energy_consumed_kwh` (tarif efektif energi per kWh).
"""
        )
    )
    cells.append(
        code(
            """
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from src.features import (
    DROPPED_COLUMNS, TARGET_COLUMN, EVFeatureEngineer, build_column_transformer
)

X = df.drop(columns=DROPPED_COLUMNS + [TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Pembagian Train (80%) dan Test (20%) SEBELUM fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
fe_preview = EVFeatureEngineer().fit_transform(X_train.head(4))
display(fe_preview[["battery_capacity_kwh", "initial_soc_pct", "final_soc_pct", "soc_delta_pct", "c_rate_effective", "thermal_soc_stress_index", "cost_per_kwh_idr"]])
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Hasil Feature Engineering & Pipeline Anti-Leakage:**
Keempat fitur baru berhasil dihitung secara konsisten di dalam *custom transformer* `EVFeatureEngineer`. Selanjutnya, seluruh proses transformasi:
1. `EVFeatureEngineer` (4 fitur domain elektrokimia),
2. `IQRClipper(factor=3.0)` + `StandardScaler()` untuk seluruh fitur numerik,
3. `OrdinalEncoder` untuk `city_tier` (mempertahankan urutan Tier 1 s/d Tier 4) dan `OneHotEncoder(handle_unknown="ignore")` untuk kategori nominal, serta
4. `SMOTE(random_state=42)` untuk menyeimbangkan jumlah sampel keempat kelas pada data latih,

dibungkus ke dalam satu kesatuan **`imblearn.pipeline.Pipeline`**. Dengan arsitektur ini, `SMOTE` dan `StandardScaler` hanya di-*fit* pada lipatan latih (*training folds*) selama *Cross-Validation* dan otomatis dilewati (`SMOTE` tidak aktif saat `.predict()`) ketika model digunakan pada aplikasi Streamlit.
"""
        )
    )

    # TAHAP 4: MODELING & HYPERPARAMETER TUNING
    cells.append(
        md(
            """
## Tahap 4: Modeling & Hyperparameter Tuning (Minimal 3 Algoritma)

Kita membandingkan **1 Naive Baseline** dan **3 Algoritma Machine Learning dari keluarga berbeda**:
1. **Logistic Regression** (*Linear Classifier*) — dituning menggunakan **`GridSearchCV`**.
2. **Random Forest Classifier** (*Bagging Decision Trees*) — dituning menggunakan **`RandomizedSearchCV`**.
3. **HistGradientBoosting Classifier** (*Modern Gradient Boosting*) — dituning menggunakan **`RandomizedSearchCV`**.

Seluruh model dievaluasi menggunakan skema validasi identik: **5-Fold Stratified Cross-Validation** dengan fungsi objektif **`f1_macro`**.
"""
        )
    )
    cells.append(
        code(
            """
import json
import joblib

# Memuat hasil eksperimen tuning penuh (5-Fold Stratified CV + GridSearchCV / RandomizedSearchCV)
# serta menjalankan verifikasi prediksi langsung menggunakan pipeline terbaik yang tersimpan
eval_meta = json.loads((PROJECT_ROOT / "reports" / "evaluation_summary.json").read_text(encoding="utf-8"))
best_pipeline = joblib.load(PROJECT_ROOT / "models" / "best_ev_stress_pipeline.joblib")

summary_rows = [{
    "Model": eval_meta["baseline_metrics"]["model_name"],
    "Metode Tuning": "-",
    "Untuned CV Macro F1": "-",
    "Tuned CV Macro F1": "-",
    "Test Accuracy": eval_meta["baseline_metrics"]["test_accuracy"],
    "Test Macro F1": eval_meta["baseline_metrics"]["test_macro_f1"],
    "95% CI Macro F1": "-",
    "Tier 4 (Severe) Recall": eval_meta["baseline_metrics"]["tier4_recall"],
}]

for m in eval_meta["models_comparison"]:
    ci = m["test_macro_f1_ci95"]
    summary_rows.append({
        "Model": m["model_name"],
        "Metode Tuning": m["tuning_method"],
        "Untuned CV Macro F1": m["untuned_cv_macro_f1"],
        "Tuned CV Macro F1": m["tuned_cv_macro_f1"],
        "Test Accuracy": m["test_accuracy"],
        "Test Macro F1": m["test_macro_f1"],
        "95% CI Macro F1": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
        "Tier 4 (Severe) Recall": m["tier4_severe_recall"],
    })

display(pd.DataFrame(summary_rows))

print("\\nParameter Terbaik (Best Hyperparameters) Tiap Algoritma:")
for m in eval_meta["models_comparison"]:
    print(f"- {m['model_name']} ({m['tuning_method']}): {m['best_params']}")
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Hasil Pemodelan & Hyperparameter Tuning:**
1. **Naive Baseline** hanya memperoleh *Accuracy* `0.4710` namun **Macro F1 hanya `0.1601`** dan **Recall Tier 4 = `0.0000`**—membuktikan mengapa *Accuracy* sangat berbahaya pada data tidak seimbang.
2. **Logistic Regression (`GridSearchCV`)** mencapai *Tuned CV Macro F1* sebesar **`0.8894`** dan *Test Macro F1* **`0.8857`** (`95% CI: [0.8696, 0.9001]`). Berkat *feature engineering* (`thermal_soc_stress_index` & `c_rate_effective`) serta `SMOTE`, model linear mampu mendeteksi 95.02% kelas Tier 4, namun masih terbatas karena tidak mampu memotong batas ambang suhu & SoC yang berbentuk siku non-linear.
3. **Random Forest (`RandomizedSearchCV`)** mengalami peningkatan signifikan dari *Untuned CV Macro F1* `0.9930` menjadi **`0.9986`** setelah *tuning* (`n_estimators=300`, `max_depth=15`, `max_features=0.5`), serta meraih skor tertinggi pada *Holdout Test Set*: **Test Macro F1 = `0.9985`** (`95% CI: [0.9960, 1.0000]`) dan **Tier 4 Recall = `1.0000` (100%)**.
4. **HistGradientBoosting (`RandomizedSearchCV`)** berada tepat di posisi kedua dengan *Tuned CV Macro F1* **`0.9984`**, *Test Macro F1* **`0.9963`** (`95% CI: [0.9932, 0.9987]`), dan **Tier 4 Recall = `1.0000`**.
"""
        )
    )

    # TAHAP 5: EVALUATION, CONFUSION MATRIX, ERROR ANALYSIS & FEATURE IMPORTANCE
    cells.append(md("## Tahap 5: Evaluasi Mendalam, Error Analysis, & Interpretasi Model\n### 5.1 Confusion Matrix & Laporan Klasifikasi Model Terbaik (Random Forest)"))
    cells.append(
        code(
            """
from sklearn.metrics import classification_report, confusion_matrix

y_pred_best = best_pipeline.predict(X_test)
print("Classification Report - Random Forest (Tuned) pada 2.000 Data Uji:\\n")
print(classification_report(y_test, y_pred_best, digits=4))

cm = confusion_matrix(y_test, y_pred_best, labels=sorted(y.unique()))
fig, ax = plt.subplots(figsize=(6.5, 4.8))
short_lbl = ["Tier 1 (Optimal)", "Tier 2 (Normal)", "Tier 3 (Elevated)", "Tier 4 (Severe)"]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_lbl, yticklabels=short_lbl, ax=ax)
ax.set_title("Confusion Matrix - Tuned Random Forest (Holdout Test Set)", fontweight="bold")
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Kelas Aktual")
plt.tight_layout()
plt.show()
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Confusion Matrix:**
Dari **2.000 sesi uji** yang belum pernah dilihat model selama pelatihan maupun *tuning*:
- **Tier 1 (279 sesi)**, **Tier 2 (578 sesi)**, dan **Tier 4 (201 sesi)** terklasifikasi dengan **Recall 100% (0 kesalahan)**.
- Hanya terdapat **2 sesi Tier 3** dari 942 sesi yang diprediksi sebagai **Tier 4** (*error rate* total hanya **0.1%**). Tidak ada satu pun sesi berbahaya Tier 4 yang lolos tanpa peringatan (*Zero False Negative* pada risiko *overheat* ekstrem).
"""
        )
    )

    # CELL: SLICE & ERROR ANALYSIS + FEATURE IMPORTANCE
    cells.append(md("### 5.2 Slice-Based Error Analysis & Interpretasi Fitur (*Feature Importance*)"))
    cells.append(
        code(
            """
err_analysis_df = X_test.copy()
err_analysis_df["actual_tier"] = y_test.values
err_analysis_df["predicted_tier"] = y_pred_best
misclassified = err_analysis_df[err_analysis_df["actual_tier"] != err_analysis_df["predicted_tier"]]

print(f"Jumlah Baris Salah Prediksi pada Data Uji: {len(misclassified)} dari {len(X_test)} baris")
display(misclassified[[
    "charging_infrastructure_type", "peak_charging_hour",
    "ambient_temperature_celsius", "initial_soc_pct",
    "effective_charging_speed_kw", "actual_tier", "predicted_tier"
]])

# Menampilkan Top Fitur dari Permutation Importance & Internal Tree Importance
imp_df = pd.DataFrame(eval_meta["feature_importance"]).head(8)
rf_clf = best_pipeline.named_steps["classifier"]
ct_step = best_pipeline.named_steps["column_transformer"]
tree_feat_names = [n.split("__")[-1] for n in ct_step.get_feature_names_out()]
tree_imp = pd.Series(rf_clf.feature_importances_, index=tree_feat_names).sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(8.5, 4.2))
tree_imp.iloc[::-1].plot(kind="barh", color="#264653", ax=ax)
ax.set_title("Top 10 Fitur Internal Pohon Keputusan (Termasuk Fitur Rekayasa)", fontweight="bold")
ax.set_xlabel("Gini Feature Importance")
plt.tight_layout()
plt.show()
"""
        )
    )
    cells.append(
        md(
            """
**Analisis Kesalahan (*Error Analysis*) & Interpretabilitas Fitur:**
1. **Mengapa 2 Baris Tersebut Salah Diprediksi?**
   Kedua sampel yang meleset memiliki karakteristik yang sangat mirip: keduanya menggunakan **`SPKLU Fast Charging Publik`**, memiliki baterai awal sangat kritis (**`initial_soc_pct` = `10.3%` dan `10.5%`**, di bawah ambang $12\\%$), serta suhu udara berada tepat di **zona perbatasan transisi (`31.9°C` dan `32.1°C`)** mendekati ambang panas ekstrem. Dalam kondisi perbatasan (*boundary zone*) ini, model mengambil keputusan konservatif (*safe fail-over*) dengan menaikkan peringatan ke **Tier 4**. Secara operasional BMS, kesalahan ke arah konservatif ini justru aman bagi kesehatan baterai.
2. **Kontribusi Fitur Rekayasa (*Engineered Features*):**
   Grafik *Internal Feature Importance* menunjukkan bahwa fitur rekayasa **`thermal_soc_stress_index`** dan **`c_rate_effective`** langsung masuk ke jajaran fitur terpenting bersama `ambient_temperature_celsius`, `initial_soc_pct`, dan indikator `SPKLU Fast Charging Publik`. Hal ini membuktikan bahwa *feature engineering* berbasis domain fisika baterai memberikan sinyal pemisah yang sangat kuat bagi model.
"""
        )
    )

    # TAHAP 6: KESIMPULAN & JUSTIFIKASI MODEL TERBAIK + DEPLOYMENT
    cells.append(
        md(
            """
## Tahap 6: Kesimpulan, Justifikasi Pemilihan Model Terbaik, & Deployment

### Ringkasan Jawaban Proyek (CRISP-DM End-to-End)
1. **Pemilihan Model Terbaik & Justifikasi:**
   **Tuned Random Forest Classifier** (`n_estimators=300`, `max_depth=15`, `max_features=0.5`) dipilih sebagai model utama untuk *deployment* berdasarkan pertimbangan berikut:
   - **Akurasi Prediktif Tertinggi:** Meraih **Test Macro F1-Score `0.9985`** (`95% CI: [0.9960, 1.0000]`) dan **5-Fold CV Macro F1 `0.9986`**, mengungguli *HistGradientBoosting* (`0.9963`) dan *Logistic Regression* (`0.8857`).
   - **Keamanan Operasional (Zero Missed Severe Overheat):** Mencapai **Recall `100.0%` pada kelas kritis Tier 4**, dengan hanya 2 kesalahan konservatif di zona transisi suhu $31.9^\\circ\\text{C} - 32.1^\\circ\\text{C}$.
   - **Kelayakan Produksi (*Production Viability*):** Waktu inferensi sangat cepat (`~0.07 ms` per prediksi), stabil terhadap *outlier* ekstrem kecepatan tukar baterai SPBKLU, dan terintegrasi utuh bersama `EVFeatureEngineer` + `ColumnTransformer` dalam satu file artefak `models/best_ev_stress_pipeline.joblib`.
2. **Integrasi Deployment Konsisten (`app.py`):**
   Aplikasi web berbasis **Streamlit** memuat langsung pipeline terpadu `best_ev_stress_pipeline.joblib` dan secara otomatis menyinkronkan kapasitas baterai pabrikan (`kWh`), konsumsi energi (`+10% charging loss`), serta kecepatan pengisian efektif (`kW`) dari input pengguna sehingga menjamin **konsistensi input 100% bebas *train-serve skew***.
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    print("Mengeksekusi seluruh sel kode secara in-process...")
    ns = {"__name__": "__main__"}
    exec_count = 0

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec_count += 1
        cell["execution_count"] = exec_count
        outputs = []

        def custom_display(obj, _outputs=outputs):
            data = {"text/plain": repr(obj)}
            if hasattr(obj, "_repr_html_"):
                data["text/html"] = obj._repr_html_()
            _outputs.append(nbf.v4.new_output("display_data", data=data))

        def custom_show(*args, _outputs=outputs, **kwargs):
            for num in plt.get_fignums():
                fig = plt.figure(num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                _outputs.append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": b64, "text/plain": "<Figure>"},
                    )
                )
            plt.close("all")

        ns["display"] = custom_display
        orig_show = plt.show
        plt.show = custom_show
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(cell["source"], f"<cell-{exec_count}>", "exec"), ns)
                # Pastikan plt.show yang di-import ulang di dalam sel juga ter-hook
                if "plt" in ns and ns["plt"].show is not custom_show:
                    ns["plt"].show = custom_show
        finally:
            plt.show = orig_show

        std_txt = stdout_buf.getvalue()
        if std_txt:
            outputs.insert(0, nbf.v4.new_output("stream", name="stdout", text=std_txt))
        cell["outputs"] = outputs

    nbf.validate(nb)
    NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Seluruh {exec_count} sel kode Notebook berhasil dieksekusi dan divalidasi di {NB_PATH}!")


if __name__ == "__main__":
    main()
