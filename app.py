"""Aplikasi Deployment Streamlit (Modern EV Dark Mode):
Prediksi Tingkat Beban Stres Pengisian Baterai Motor Listrik (EV) berbasis CRISP-DM."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import DROPPED_COLUMNS, EVFeatureEngineer, TARGET_COLUMN, build_column_transformer
from src.ui_components import (
    get_global_css,
    render_battery_and_thermal_svg_html,
    render_crisp_dm_cards_html,
    render_probability_bars_html,
    render_status_and_kpis_html,
    render_topbar_html,
)

DATA_PATH = BASE_DIR / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv"
MODEL_PATH = BASE_DIR / "models" / "best_ev_stress_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
FIG_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="EV BMS Telemetry & Stress Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIER_COLOR_DOMAIN = [
    "Tier 1 - Optimal Cold/Home Charging",
    "Tier 2 - Normal Fleet Operating",
    "Tier 3 - Elevated Thermal Load",
    "Tier 4 - Severe Fast-Charge/Overheat Stress",
]
TIER_COLOR_RANGE = ["#10B981", "#38BDF8", "#F59E0B", "#EF4444"]

DEFAULT_TARIFF_PER_KWH = {
    "Home Charging PLN Rumah Tangga": 1550.0,
    "Commercial Fleet Depot Depot": 1800.0,
    "SPKLU Fast Charging Publik": 3400.0,
    "SPBKLU Battery Swap Station": 9000.0,
}

PRESETS = {
    "Kustom (Atur Manual)": None,
    "Skenario 1: Aman - Cas Rumah Malam (Tier 1)": {
        "province": "DI Yogyakarta",
        "city_tier": "Tier 3 Kota Sedang Nusantara",
        "vehicle_brand_model": "Gesits Raya G1",
        "user_segment": "Komuter Harian Pekerja",
        "charging_infrastructure_type": "Home Charging PLN Rumah Tangga",
        "payment_method": "Token Listrik Prabayar Rumah",
        "peak_charging_hour": "Night Home Charging 22:00-05:00",
        "initial_soc_pct": 24.0,
        "final_soc_pct": 100.0,
        "charging_duration_minutes": 165,
        "ambient_temperature_celsius": 25.2,
        "daily_travel_distance_km": 42.0,
        "battery_health_soh_pct": 98.0,
    },
    "Skenario 2: Normal - Tukar Baterai SPBKLU (Tier 2)": {
        "province": "DKI Jakarta",
        "city_tier": "Tier 1 Metropolitan Jabodetabek & Surabaya",
        "vehicle_brand_model": "Smoot Zuzu Battery-Swap",
        "user_segment": "Driver Ojek Online Komersial",
        "charging_infrastructure_type": "SPBKLU Battery Swap Station",
        "payment_method": "Langganan Kuota Swap Baterai",
        "peak_charging_hour": "Evening Peak 17:00-21:00",
        "initial_soc_pct": 25.0,
        "final_soc_pct": 99.0,
        "charging_duration_minutes": 2,
        "ambient_temperature_celsius": 28.8,
        "daily_travel_distance_km": 115.0,
        "battery_health_soh_pct": 94.5,
    },
    "Skenario 3: Kritis - Fast Charge Siang Terik (Tier 4)": {
        "province": "Jawa Timur",
        "city_tier": "Tier 1 Metropolitan Jabodetabek & Surabaya",
        "vehicle_brand_model": "Polytron Fox-R",
        "user_segment": "Driver Ojek Online Komersial",
        "charging_infrastructure_type": "SPKLU Fast Charging Publik",
        "payment_method": "PLN Mobile E-Wallet",
        "peak_charging_hour": "Afternoon Commute 12:00-15:00",
        "initial_soc_pct": 7.0,
        "final_soc_pct": 92.5,
        "charging_duration_minutes": 48,
        "ambient_temperature_celsius": 34.8,
        "daily_travel_distance_km": 145.0,
        "battery_health_soh_pct": 90.5,
    },
}


@st.cache_resource
def load_artifacts():
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    try:
        pipeline = joblib.load(MODEL_PATH)
    except Exception:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(DATA_PATH)
        X = df.drop(columns=DROPPED_COLUMNS + [TARGET_COLUMN])
        y = df[TARGET_COLUMN]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
        pipeline = ImbPipeline(
            steps=[
                ("feature_engineer", EVFeatureEngineer()),
                ("column_transformer", build_column_transformer(iqr_factor=3.0)),
                ("smote", SMOTE(random_state=42)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300, max_depth=15, max_features=0.5,
                        min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
    return pipeline, metadata


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def apply_preset():
    preset = PRESETS.get(st.session_state["preset_selector"])
    if preset:
        for k, v in preset.items():
            st.session_state[k] = v


def init_state():
    defaults = PRESETS["Skenario 2: Normal - Tukar Baterai SPBKLU (Tier 2)"]
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_sidebar_controls(ui_opts: dict) -> dict:
    with st.sidebar:
        st.markdown(
            '<div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin-bottom:2px;">Panel Kontrol Telemetri</div>'
            '<div style="font-size:0.78rem;color:#94A3B8;margin-bottom:12px;">Atur parameter kendaraan &amp; sesi pengisian</div>',
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Preset Skenario Demo",
            options=list(PRESETS.keys()),
            index=2,
            key="preset_selector",
            on_change=apply_preset,
            help="Pilih skenario siap pakai untuk demo cepat saat presentasi.",
        )

        st.divider()
        st.caption("1. PROFIL KENDARAAN & PENGGUNA")
        brand = st.selectbox("Merek & Tipe Motor", ui_opts["vehicle_brands"], key="vehicle_brand_model")
        battery_cap = float(ui_opts["brand_capacity_kwh"][brand])
        default_eff = float(ui_opts["brand_efficiency_kwh_per_km"][brand])
        st.caption(f"Spesifikasi Pabrikan: **{battery_cap:.2f} kWh** • **{default_eff:.4f} kWh/km**")

        user_seg = st.selectbox("Segmen Pengguna", ui_opts["user_segments"], key="user_segment")
        province = st.selectbox("Provinsi", ui_opts["provinces"], key="province")
        city_tier = st.selectbox("Kelas Kota (City Tier)", ui_opts["city_tiers"], key="city_tier")
        daily_km = st.slider("Jarak Tempuh Harian (km)", 15.0, 180.0, step=1.0, key="daily_travel_distance_km")
        soh_pct = st.slider("Kesehatan Baterai / SoH (%)", 84.5, 100.0, step=0.5, key="battery_health_soh_pct")

        st.divider()
        st.caption("2. PARAMETER PENGISIAN & CUACA")
        infra = st.selectbox("Infrastruktur Pengisian", ui_opts["infrastructure_types"], key="charging_infrastructure_type")
        peak_hour = st.selectbox("Waktu Pengisian", ui_opts["peak_hours"], key="peak_charging_hour")
        payment = st.selectbox("Metode Pembayaran", ui_opts["payment_methods"], key="payment_method")
        ambient_temp = st.slider("Suhu Udara Lingkungan (°C)", 24.0, 37.0, step=0.1, key="ambient_temperature_celsius")
        init_soc = st.slider("Baterai Awal / Initial SoC (%)", 5.0, 35.0, step=0.5, key="initial_soc_pct")
        final_soc = st.slider("Target Baterai Akhir / Final SoC (%)", 85.0, 100.0, step=0.5, key="final_soc_pct")
        duration_min = st.number_input("Durasi Pengisian / Swap (Menit)", 1, 240, step=1, key="charging_duration_minutes")

        soc_delta = max(final_soc - init_soc, 1.0)
        auto_energy = round(1.10 * battery_cap * (soc_delta / 100.0), 2)
        auto_speed = round(auto_energy / (float(duration_min) / 60.0), 2)
        auto_cost = 12000.0 if infra == "SPBKLU Battery Swap Station" else float(
            max(2500, min(14000, round((auto_energy * DEFAULT_TARIFF_PER_KWH.get(infra, 2500.0)) / 100.0) * 100))
        )

        with st.expander("Kalibrasi Daya & Biaya Lanjutan (Opsional)"):
            manual = st.checkbox("Override kalkulasi otomatis", value=False)
            if manual:
                energy_kwh = st.number_input("Energi Terpakai (kWh)", 0.5, 5.0, float(auto_energy), 0.05)
                eff_speed_kw = st.number_input("Daya Efektif (kW)", 0.3, 105.0, float(auto_speed), 0.1)
                cost_idr = st.number_input("Biaya Sesi (Rp)", 2500.0, 20000.0, float(auto_cost), 500.0)
                eff_kwh_km = st.number_input("Konsumsi (kWh/km)", 0.020, 0.045, float(default_eff), 0.001, format="%.4f")
            else:
                energy_kwh, eff_speed_kw, cost_idr, eff_kwh_km = auto_energy, auto_speed, auto_cost, default_eff
                st.caption("Dihitung otomatis sesuai fisika kapasitas baterai (+10% AC-DC loss).")

    return {
        "province": province,
        "city_tier": city_tier,
        "vehicle_brand_model": brand,
        "user_segment": user_seg,
        "charging_infrastructure_type": infra,
        "battery_capacity_kwh": battery_cap,
        "initial_soc_pct": float(init_soc),
        "final_soc_pct": float(final_soc),
        "energy_consumed_kwh": float(energy_kwh),
        "charging_duration_minutes": int(duration_min),
        "charging_cost_idr": float(cost_idr),
        "payment_method": payment,
        "daily_travel_distance_km": float(daily_km),
        "ambient_temperature_celsius": float(ambient_temp),
        "peak_charging_hour": peak_hour,
        "energy_efficiency_kwh_per_km": float(eff_kwh_km),
        "battery_health_soh_pct": float(soh_pct),
        "effective_charging_speed_kw": float(eff_speed_kw),
    }


def render_eda_tab(df: pd.DataFrame):
    st.markdown("#### Alur Kerja End-to-End CRISP-DM")
    st.markdown(render_crisp_dm_cards_html(), unsafe_allow_html=True)

    st.markdown("#### Eksplorasi Interaktif Dataset Telemetri EV (10.000 Sesi)")
    f1, f2 = st.columns(2)
    sel_brands = f1.multiselect("Filter Merek Motor", sorted(df["vehicle_brand_model"].unique()), default=sorted(df["vehicle_brand_model"].unique()))
    sel_infras = f2.multiselect("Filter Infrastruktur Pengisian", sorted(df["charging_infrastructure_type"].unique()), default=sorted(df["charging_infrastructure_type"].unique()))

    sub = df[df["vehicle_brand_model"].isin(sel_brands) & df["charging_infrastructure_type"].isin(sel_infras)]
    if sub.empty:
        st.warning("Tidak ada data yang cocok dengan filter. Pilih minimal satu merek dan infrastruktur.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sesi Terfilter", f"{len(sub):,}")
    k2.metric("Rata-rata Suhu Ambien", f"{sub['ambient_temperature_celsius'].mean():.1f} °C")
    k3.metric("Rata-rata Kesehatan Baterai", f"{sub['battery_health_soh_pct'].mean():.1f}%")
    tier4_pct = (sub[TARGET_COLUMN] == "Tier 4 - Severe Fast-Charge/Overheat Stress").mean() * 100
    k4.metric("Proporsi Risiko Kritis (Tier 4)", f"{tier4_pct:.1f}%")

    c_left, c_right = st.columns(2)
    with c_left:
        infra_agg = sub.groupby(["charging_infrastructure_type", TARGET_COLUMN]).size().reset_index(name="jumlah")
        chart_infra = (
            alt.Chart(infra_agg)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("jumlah:Q", title="Jumlah Sesi", stack="normalize", axis=alt.Axis(format="%")),
                y=alt.Y("charging_infrastructure_type:N", title=None),
                color=alt.Color(f"{TARGET_COLUMN}:N", title="Stress Tier", scale=alt.Scale(domain=TIER_COLOR_DOMAIN, range=TIER_COLOR_RANGE)),
                tooltip=["charging_infrastructure_type", TARGET_COLUMN, "jumlah"],
            )
            .properties(height=280, title="Proporsi Stress Tier per Infrastruktur")
        )
        st.altair_chart(chart_infra, use_container_width=True)

    with c_right:
        samp = sub.sample(min(900, len(sub)), random_state=42)
        chart_scatter = (
            alt.Chart(samp)
            .mark_circle(size=48, opacity=0.78)
            .encode(
                x=alt.X("ambient_temperature_celsius:Q", title="Suhu Udara (°C)", scale=alt.Scale(domain=[23.5, 37.0])),
                y=alt.Y("initial_soc_pct:Q", title="Initial SoC (%)", scale=alt.Scale(domain=[4.0, 36.0])),
                color=alt.Color(f"{TARGET_COLUMN}:N", title="Stress Tier", scale=alt.Scale(domain=TIER_COLOR_DOMAIN, range=TIER_COLOR_RANGE)),
                tooltip=["vehicle_brand_model", "charging_infrastructure_type", "ambient_temperature_celsius", "initial_soc_pct", TARGET_COLUMN],
            )
            .properties(height=280, title="Interaksi Suhu Udara vs Initial SoC (Pola Non-Linear)")
        )
        st.altair_chart(chart_scatter, use_container_width=True)

    with st.expander("Lihat Sampel Tabel Dataset & Grafik Statis Laporan"):
        st.dataframe(sub.head(25), use_container_width=True)
        g1, g2 = st.columns(2)
        if (FIG_DIR / "01_target_distribution.png").exists():
            g1.image(str(FIG_DIR / "01_target_distribution.png"), caption="Distribusi Kelas Target (Rasio Imbalance 4.7:1)")
        if (FIG_DIR / "03_outliers_and_infra.png").exists():
            g2.image(str(FIG_DIR / "03_outliers_and_infra.png"), caption="Analisis Outlier Kecepatan Swap SPBKLU")


def render_eval_tab(meta: dict):
    st.markdown("#### Perbandingan 3 Algoritma Machine Learning (5-Fold Stratified CV + SMOTE)")
    comp_rows, chart_rows = [], []
    for r in meta["models_comparison"]:
        ci = r["test_macro_f1_ci95"]
        comp_rows.append({
            "Algoritma": r["model_name"],
            "Metode Tuning": r["tuning_method"],
            "CV Macro F1 (Default)": r["untuned_cv_macro_f1"],
            "CV Macro F1 (Tuned)": r["tuned_cv_macro_f1"],
            "Test Accuracy": r["test_accuracy"],
            "Test Macro F1": r["test_macro_f1"],
            "95% Bootstrap CI": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
            "Tier 4 (Severe) Recall": r["tier4_severe_recall"],
            "Latensi (ms/baris)": r["inference_ms_per_row"],
        })
        for metric_lbl, val in [
            ("5-Fold CV Macro F1", r["tuned_cv_macro_f1"]),
            ("Holdout Test Macro F1", r["test_macro_f1"]),
            ("Tier-4 Severe Recall", r["tier4_severe_recall"]),
        ]:
            chart_rows.append({"Algoritma": r["model_name"], "Metrik": metric_lbl, "Skor": val})

    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

    col_chart, col_imp = st.columns(2)
    with col_chart:
        bar_eval = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Metrik:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0.8, 1.01]), title="Skor (0.80 - 1.00)"),
                color=alt.Color("Algoritma:N", scale=alt.Scale(range=["#38BDF8", "#10B981", "#F59E0B"])),
                xOffset="Algoritma:N",
                tooltip=["Algoritma", "Metrik", alt.Tooltip("Skor:Q", format=".4f")],
            )
            .properties(height=280, title="Perbandingan Metrik Utama Pasca-Tuning")
        )
        st.altair_chart(bar_eval, use_container_width=True)

    with col_imp:
        imp_df = pd.DataFrame(meta["feature_importance"]).query("importance_mean > 0").head(8)
        bar_imp = (
            alt.Chart(imp_df)
            .mark_bar(color="#10B981", cornerRadiusEnd=4)
            .encode(
                x=alt.X("importance_mean:Q", title="Penurunan Macro F1 Saat Fitur Diacak"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("importance_mean:Q", format=".4f")],
            )
            .properties(height=280, title="Permutation Feature Importance (Random Forest)")
        )
        st.altair_chart(bar_imp, use_container_width=True)

    err = meta["error_analysis"]
    st.markdown(f"#### Error Analysis pada Holdout Test Set ({err['total_errors']} Error dari {err['test_samples']:,} Sesi • {err['error_rate_pct']}%)")
    st.info(
        "Seluruh sesi kritis **Tier 4 (201 sesi uji)** terdeteksi **100% (0 False Negative)**. "
        "Hanya terdapat 2 sesi **Tier 3** pada `SPKLU Fast Charging Publik` dengan baterai kritis (~10.4% SoC) "
        "dan suhu perbatasan transisi (`31.9°C` dan `32.1°C`) yang diprediksi secara konservatif sebagai **Tier 4**."
    )
    if err["sample_misclassifications"]:
        st.dataframe(pd.DataFrame(err["sample_misclassifications"]), use_container_width=True)

    with st.expander("Lihat Confusion Matrix Lengkap Ketiga Model"):
        if (FIG_DIR / "06_confusion_matrices.png").exists():
            st.image(str(FIG_DIR / "06_confusion_matrices.png"), caption="Confusion Matrix pada 2.000 Data Uji")


def main():
    st.markdown(get_global_css(), unsafe_allow_html=True)
    if not META_PATH.exists():
        st.error("Metadata model belum ditemukan. Jalankan `python src/train_and_evaluate.py` terlebih dahulu.")
        return

    pipeline, meta = load_artifacts()
    ui_opts = meta["ui_options"]
    init_state()

    row_dict = render_sidebar_controls(ui_opts)
    st.markdown(
        render_topbar_html(meta["best_model_name"], row_dict["vehicle_brand_model"], row_dict["charging_infrastructure_type"]),
        unsafe_allow_html=True,
    )

    tab_bms, tab_eda, tab_eval = st.tabs([
        "Telemetri & Prediksi BMS",
        "Eksplorasi Data (EDA) & CRISP-DM",
        "Evaluasi 3 Model & Error Analysis",
    ])

    with tab_bms:
        if row_dict["final_soc_pct"] <= row_dict["initial_soc_pct"]:
            st.error("Validasi Input: Target Baterai Akhir (Final SoC) wajib lebih tinggi dari Baterai Awal (Initial SoC).")
        else:
            input_df = pd.DataFrame([row_dict])[ui_opts["feature_columns_order"]]
            eng_df = EVFeatureEngineer().transform(input_df)
            pred_class = pipeline.predict(input_df)[0]
            pred_proba = list(pipeline.predict_proba(input_df)[0])
            classes = list(pipeline.classes_)
            top_conf = max(pred_proba) * 100.0

            hero_left, hero_right = st.columns([1.15, 1.0], gap="medium")
            with hero_left:
                st.markdown(
                    render_status_and_kpis_html(
                        pred_class=pred_class,
                        confidence_pct=top_conf,
                        energy_kwh=row_dict["energy_consumed_kwh"],
                        speed_kw=row_dict["effective_charging_speed_kw"],
                        c_rate=float(eng_df["c_rate_effective"].iloc[0]),
                        cost_idr=row_dict["charging_cost_idr"],
                    ),
                    unsafe_allow_html=True,
                )
            with hero_right:
                st.markdown(
                    render_battery_and_thermal_svg_html(
                        init_soc=row_dict["initial_soc_pct"],
                        final_soc=row_dict["final_soc_pct"],
                        battery_cap=row_dict["battery_capacity_kwh"],
                        soh_pct=row_dict["battery_health_soh_pct"],
                        ambient_temp=row_dict["ambient_temperature_celsius"],
                        thermal_idx=float(eng_df["thermal_soc_stress_index"].iloc[0]),
                        pred_class=pred_class,
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown(render_probability_bars_html(classes, pred_proba), unsafe_allow_html=True)

            with st.expander("Detail Fitur Rekayasa (Feature Engineering) yang Dikirim ke Model"):
                fe_summary = pd.DataFrame([{
                    "Delta SoC (%)": round(float(eng_df["soc_delta_pct"].iloc[0]), 2),
                    "Effective C-Rate (C)": round(float(eng_df["c_rate_effective"].iloc[0]), 3),
                    "Thermal-SoC Stress Index": round(float(eng_df["thermal_soc_stress_index"].iloc[0]), 3),
                    "Tarif Efektif (Rp/kWh)": round(float(eng_df["cost_per_kwh_idr"].iloc[0]), 0),
                }])
                st.dataframe(fe_summary, use_container_width=True)

    with tab_eda:
        render_eda_tab(load_dataset())

    with tab_eval:
        render_eval_tab(meta)


if __name__ == "__main__":
    main()
