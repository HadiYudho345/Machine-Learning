"""Aplikasi Deployment Streamlit: Prediksi Tingkat Beban Stres Pengisian Baterai Motor Listrik (EV).
Memenuhi tahapan Deployment CRISP-DM dengan validasi dan konsistensi fisik input."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Import modul custom transformer agar joblib dapat memuat pipeline dengan mulus
from src.features import EVFeatureEngineer  # noqa: F401

MODEL_PATH = BASE_DIR / "models" / "best_ev_stress_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
FIG_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="EV Charging Stress Predictor - CRISP-DM",
    page_icon="⚡",
    layout="wide",
)

TIER_INFO = {
    "Tier 1 - Optimal Cold/Home Charging": {
        "color": "#1b9e77",
        "bg": "#e8f8f3",
        "badge": " AMAN / OPTIMAL (TIER 1)",
        "advice": (
            "Kondisi pengisian sangat ideal! Suhu lingkungan sejuk dan arus pengisian stabil "
            "meminimalkan degradasi sel baterai jangka panjang."
        ),
    },
    "Tier 2 - Normal Fleet Operating": {
        "color": "#2b6cb0",
        "bg": "#ebf4ff",
        "badge": " NORMAL OPERASIONAL (TIER 2)",
        "advice": (
            "Beban termal dan elektrokimia berada dalam batas aman operasional harian. "
            "Pertahankan SoC awal di atas 15–20% sebelum pengisian berikutnya."
        ),
    },
    "Tier 3 - Elevated Thermal Load": {
        "color": "#d97706",
        "bg": "#fef7e6",
        "badge": " WASPADA BEBAN TERMAL MENINGKAT (TIER 3)",
        "advice": (
            "Terdeteksi peningkatan tekanan panas akibat suhu udara cukup tinggi atau pemulihan dari "
            "baterai kritis (<12% SoC). Istirahatkan motor 10–15 menit di tempat teduh sebelum/sesudah pengisian."
        ),
    },
    "Tier 4 - Severe Fast-Charge/Overheat Stress": {
        "color": "#dc2626",
        "bg": "#feecec",
        "badge": " KRITIS / RISIKO OVERHEAT EKSTREM (TIER 4)",
        "advice": (
            "PERINGATAN BMS: Kombinasi Fast-Charging pada suhu udara menyengat dan/atau Deep-Discharge "
            "berisiko mempercepat degradasi katoda baterai! Disarankan menunda fast-charging hingga suhu turun, "
            "membatasi pengisian maksimal 80–85% SoC, atau beralih ke slow/home charging."
        ),
    },
}

DEFAULT_TARIFF_PER_KWH = {
    "Home Charging PLN Rumah Tangga": 1550.0,
    "Commercial Fleet Depot Depot": 1800.0,
    "SPKLU Fast Charging Publik": 3400.0,
    "SPBKLU Battery Swap Station": 9000.0,
}

PRESETS = {
    "Custom (Atur Manual)": None,
    "Skenario 1: Aman - Cas Rumah Malam Hari (Tier 1)": {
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
    "Skenario 2: Normal - Tukar Baterai SPBKLU Sore (Tier 2)": {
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
    "Skenario 3: Kritis - Fast Charging Siang Terik & Baterai Tipis (Tier 4)": {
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
        # Fallback lintas versi Python/OS di cloud: bangun ulang pipeline Random Forest terbaik
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from src.features import DROPPED_COLUMNS, TARGET_COLUMN, build_column_transformer

        df = pd.read_csv(BASE_DIR / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv")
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
                        n_estimators=300,
                        max_depth=15,
                        max_features=0.5,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
    return pipeline, metadata


def apply_preset():
    choice = st.session_state["preset_selector"]
    preset = PRESETS.get(choice)
    if preset:
        for k, v in preset.items():
            st.session_state[k] = v


def init_state(ui_opts: dict):
    defaults = PRESETS["Skenario 2: Normal - Tukar Baterai SPBKLU Sore (Tier 2)"]
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error("Artefak model belum ditemukan. Jalankan `python src/train_and_evaluate.py` terlebih dahulu.")
        return

    pipeline, meta = load_artifacts()
    ui_opts = meta["ui_options"]
    init_state(ui_opts)

    st.title("⚡ Sistem Prediksi Beban Stres Pengisian Baterai Motor Listrik (EV)")
    st.caption(
        f"Proyek End-to-End Machine Learning (CRISP-DM) | Model Aktif: **{meta['best_model_name']}** "
        "(Dilatih pada 10.000 Sesi Telemetri SPKLU & SPBKLU Indonesia)"
    )

    tab_pred, tab_eval = st.tabs(["🔍 Simulasi & Prediksi Real-Time", "📊 Evaluasi 3 Model & CRISP-DM"])

    with tab_pred:
        st.selectbox(
            "Pilih Skenario Cepat (Memudahkan Demo Presentasi) atau Atur Manual di Bawah:",
            options=list(PRESETS.keys()),
            index=2,
            key="preset_selector",
            on_change=apply_preset,
        )

        col_left, col_mid, col_right = st.columns(3)

        with col_left:
            st.subheader("1. Profil Kendaraan & Pengguna")
            brand = st.selectbox("Merek & Tipe Motor Listrik", ui_opts["vehicle_brands"], key="vehicle_brand_model")
            battery_cap = float(ui_opts["brand_capacity_kwh"][brand])
            default_eff = float(ui_opts["brand_efficiency_kwh_per_km"][brand])
            st.info(f"Kapasitas Baterai Pabrikan: **{battery_cap:.2f} kWh** (Konsisten Otomatis)")

            user_seg = st.selectbox("Segmen Pengguna", ui_opts["user_segments"], key="user_segment")
            province = st.selectbox("Provinsi", ui_opts["provinces"], key="province")
            city_tier = st.selectbox("Kelas Kota (City Tier)", ui_opts["city_tiers"], key="city_tier")
            daily_km = st.slider(
                "Jarak Tempuh Harian (km)", min_value=15.0, max_value=180.0, step=1.0, key="daily_travel_distance_km"
            )
            soh_pct = st.slider(
                "Kesehatan Baterai / SoH (%)", min_value=84.5, max_value=100.0, step=0.5, key="battery_health_soh_pct"
            )

        with col_mid:
            st.subheader("2. Kondisi Sesi Pengisian & Cuaca")
            infra = st.selectbox(
                "Jenis Infrastruktur Pengisian", ui_opts["infrastructure_types"], key="charging_infrastructure_type"
            )
            peak_hour = st.selectbox("Waktu Pengisian", ui_opts["peak_hours"], key="peak_charging_hour")
            payment = st.selectbox("Metode Pembayaran", ui_opts["payment_methods"], key="payment_method")
            ambient_temp = st.slider(
                "Suhu Udara Lingkungan (°C)", min_value=24.0, max_value=37.0, step=0.1, key="ambient_temperature_celsius"
            )
            init_soc = st.slider(
                "Baterai Awal / Initial SoC (%)", min_value=5.0, max_value=35.0, step=0.5, key="initial_soc_pct"
            )
            final_soc = st.slider(
                "Target Baterai Akhir / Final SoC (%)", min_value=85.0, max_value=100.0, step=0.5, key="final_soc_pct"
            )
            duration_min = st.number_input(
                "Durasi Pengisian / Penukaran (Menit)", min_value=1, max_value=240, step=1, key="charging_duration_minutes"
            )

        # Perhitungan telemetri turunan secara konsisten sesuai fisika baterai (10% charging loss)
        soc_delta = max(final_soc - init_soc, 1.0)
        auto_energy_kwh = round(1.10 * battery_cap * (soc_delta / 100.0), 2)
        auto_speed_kw = round(auto_energy_kwh / (float(duration_min) / 60.0), 2)
        if infra == "SPBKLU Battery Swap Station":
            auto_cost_idr = 12000.0
        else:
            raw_cost = auto_energy_kwh * DEFAULT_TARIFF_PER_KWH.get(infra, 2500.0)
            auto_cost_idr = float(max(2500, min(14000, round(raw_cost / 100.0) * 100)))

        with col_right:
            st.subheader("3. Telemetri Konsisten (Otomatis)")
            override_manual = st.checkbox("Ubah telemetri daya & biaya secara manual (opsional)", value=False)
            if override_manual:
                energy_kwh = st.number_input(
                    "Energi Listrik Terpakai (kWh)", min_value=0.5, max_value=5.0, value=float(auto_energy_kwh), step=0.05
                )
                eff_speed_kw = st.number_input(
                    "Kecepatan Efektif (kW)", min_value=0.3, max_value=105.0, value=float(auto_speed_kw), step=0.1
                )
                cost_idr = st.number_input(
                    "Biaya Pengisian (Rp)", min_value=2500.0, max_value=20000.0, value=float(auto_cost_idr), step=500.0
                )
                eff_kwh_km = st.number_input(
                    "Konsumsi Energi (kWh/km)", min_value=0.020, max_value=0.045, value=float(default_eff), step=0.001, format="%.4f"
                )
            else:
                energy_kwh = auto_energy_kwh
                eff_speed_kw = auto_speed_kw
                cost_idr = auto_cost_idr
                eff_kwh_km = default_eff
                st.metric("Energi Terpakai (Estimasi +10% Loss)", f"{energy_kwh:.2f} kWh")
                st.metric("Kecepatan Pengisian Efektif", f"{eff_speed_kw:.2f} kW")
                st.metric("Estimasi Biaya Sesi", f"Rp {int(cost_idr):,}")
                st.metric("Efisiensi Spesifik Motor", f"{eff_kwh_km:.4f} kWh/km")

        if final_soc <= init_soc:
            st.error("Input tidak valid: Target Baterai Akhir (Final SoC) harus lebih besar dari Baterai Awal (Initial SoC).")
            return

        # Susun DataFrame 1 baris persis sesuai urutan fitur saat training
        row_dict = {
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
        input_df = pd.DataFrame([row_dict])[ui_opts["feature_columns_order"]]
        eng_df = EVFeatureEngineer().transform(input_df)

        st.divider()
        pred_class = pipeline.predict(input_df)[0]
        pred_proba = pipeline.predict_proba(input_df)[0]
        classes = list(pipeline.classes_)
        info = TIER_INFO[pred_class]

        res_left, res_right = st.columns([1.25, 1])
        with res_left:
            st.markdown(
                f"""
                <div style="background-color:{info['bg']}; border-left: 6px solid {info['color']}; padding: 18px; border-radius: 8px;">
                    <h3 style="color:{info['color']}; margin-top:0;">Hasil Prediksi: {info['badge']}</h3>
                    <p style="font-size:15px; margin-bottom:6px;"><b>Kelas Terprediksi:</b> {pred_class}</p>
                    <p style="font-size:14.5px; margin-bottom:0;"><b>Rekomendasi Teknis BMS:</b> {info['advice']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Indikator Fitur Rekayasa (*Engineered Features*)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Delta SoC", f"+{eng_df['soc_delta_pct'].iloc[0]:.1f}%")
            m2.metric("Effective C-Rate", f"{eng_df['c_rate_effective'].iloc[0]:.2f} C")
            m3.metric("Thermal-SoC Index", f"{eng_df['thermal_soc_stress_index'].iloc[0]:.2f}")
            m4.metric("Tarif Efektif", f"Rp {int(eng_df['cost_per_kwh_idr'].iloc[0]):,}/kWh")

        with res_right:
            st.markdown("#### Distribusi Probabilitas Keyakinan Model")
            prob_df = pd.DataFrame(
                {"Stress Tier": classes, "Probabilitas (%)": [round(p * 100, 2) for p in pred_proba]}
            ).set_index("Stress Tier")
            st.bar_chart(prob_df, horizontal=True)
            st.dataframe(prob_df, use_container_width=True)

    with tab_eval:
        st.subheader("Perbandingan Performa 3 Algoritma Machine Learning (Holdout Test Set = 2.000 Sesi)")
        comp_rows = []
        for r in meta["models_comparison"]:
            comp_rows.append(
                {
                    "Algoritma": r["model_name"],
                    "Metode Tuning": r["tuning_method"],
                    "CV Macro F1 (Before Tuning)": r["untuned_cv_macro_f1"],
                    "CV Macro F1 (Tuned)": r["tuned_cv_macro_f1"],
                    "Test Accuracy": r["test_accuracy"],
                    "Test Macro F1": r["test_macro_f1"],
                    "Test ROC-AUC (OVR)": r["test_roc_auc_ovr"],
                    "Tier 4 (Severe) Recall": r["tier4_severe_recall"],
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

        g1, g2 = st.columns(2)
        if (FIG_DIR / "05_model_comparison.png").exists():
            g1.image(str(FIG_DIR / "05_model_comparison.png"), caption="Perbandingan Metrik 3 Model")
        if (FIG_DIR / "07_feature_importance.png").exists():
            g2.image(str(FIG_DIR / "07_feature_importance.png"), caption="Permutation Feature Importance Model Terbaik")
        if (FIG_DIR / "06_confusion_matrices.png").exists():
            st.image(str(FIG_DIR / "06_confusion_matrices.png"), caption="Confusion Matrix pada 2.000 Data Uji")


if __name__ == "__main__":
    main()
